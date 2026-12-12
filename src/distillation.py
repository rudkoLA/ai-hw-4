"""distillation.py
Teacher PAL (Program-Aided Language) solution generation via execution-verified
rejection sampling (`Qwen/Qwen3-4B` -> `google/gemma-3-4b-it`) on `train_split`.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from tqdm.auto import tqdm

from src.inference import LLMRunner
from src.normalization import normalize_answer
from src.prompting import (
    execute_python_snippet,
    extract_python_code,
    format_chat_prompt,
)

TEACHER_PAL_SYSTEM_UK = (
    "Ти — експерт з математики 5 класу та програміст на Python.\n"
    "Напиши короткий, чистий і точний Python-скрипт у блоці ```python ... ```, "
    "який обчислює й виводить (print) точну числову відповідь.\n"
    "Доступні вбудовані об'єкти: math, gcd, lcm, Fraction, Decimal, ROUND_HALF_UP.\n"
    "Важливі правила:\n"
    "- Для десяткових обчислень використовуй Decimal('...'), щоб уникнути похибок float.\n"
    "- Для округлення натуральних чисел (N-ROUND) використовуй шкільне округлення вгору від 5 "
    "(Decimal(n).quantize(Decimal('1E1'), rounding=ROUND_HALF_UP) або (n + k//2) // k * k).\n"
    "- Якщо в задачі просять звичайний дріб або дробову частину, використовуй Fraction і виводь f'{f.numerator}/{f.denominator}'.\n"
    "- Виводь лише саме число без одиниць вимірювання й без зайвого тексту."
)


def _score_verified_code(code: str) -> Tuple[int, int]:
    """Ranking key for selecting the cleanest verified Python snippet (lower is better).
    Prefers exact types (Decimal/Fraction/ROUND_HALF_UP) and concise scripts.
    """
    bonus = 0
    if "Decimal" in code or "Fraction" in code or "ROUND_HALF_UP" in code or "gcd" in code:
        bonus -= 1
    return (bonus, len(code))


def _load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    records[str(rec["id"])] = rec
            except json.JSONDecodeError:
                continue
    return records


def distill_pal_solutions(
    train_split_df: pd.DataFrame,
    teacher_model_id: str = "Qwen/Qwen3-4B",
    cache_path: Optional[Union[str, Path]] = None,
    k_samples: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_new_tokens: int = 384,
    batch_size: int = 128,
    backend: str = "vllm",
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    resume: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Generates and execution-verifies Python PAL solutions for `train_split_df`
    using an open teacher model (e.g. `Qwen/Qwen3-4B`).

    Each row is sampled `k_samples` times; candidates are executed in the sandbox
    and kept ONLY if `normalize_answer(exec_out) == normalize_answer(gold_answer)`.
    Also records up to one rejected wrong-answer Python snippet per row for DPO.

    Returns a DataFrame with columns:
      `id`, `skill`, `skill_title`, `statement`, `answer`,
      `verified`, `chosen_code`, `rejected_code`, `n_verified_of_k`.
    """
    cache_p = Path(cache_path) if cache_path is not None else None
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        if resume and cache_p.exists():
            cached = _load_jsonl(cache_p)
            if cached:
                print(
                    f"[Distill]: Resuming from {cache_p} "
                    f"({len(cached):,}/{len(train_split_df):,} already processed)."
                )
        elif not resume and cache_p.exists():
            cache_p.unlink()

    pending_rows = [
        row for _, row in train_split_df.iterrows() if str(row["id"]) not in cached
    ]

    if pending_rows:
        runner = LLMRunner(
            model_id=teacher_model_id,
            backend=backend,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            seed=seed,
        )
        try:
            eff_bs = max(batch_size, 64) if runner.backend == "vllm" else batch_size
            pbar = tqdm(
                range(0, len(pending_rows), eff_bs),
                desc=f"Distill ({Path(teacher_model_id).name}, k={k_samples})",
            )
            for start in pbar:
                batch_rows = pending_rows[start : start + eff_bs]
                prompts: List[str] = []
                for r in batch_rows:
                    # Teacher sees the problem + exact answer-format cue (int/decimal/fraction)
                    # Note: answer format cue is derived ONLY from train_split ground truth
                    gold_str = str(r["answer"]).strip()
                    if "/" in gold_str:
                        fmt_cue = "Формат відповіді: нескоротний звичайний дріб виду a/b (використай Fraction)."
                    elif "." in gold_str:
                        fmt_cue = "Формат відповіді: десятковий дріб через крапку (використай Decimal)."
                    else:
                        fmt_cue = "Формат відповіді: ціле число."

                    msgs = [
                        {"role": "system", "content": TEACHER_PAL_SYSTEM_UK},
                        {
                            "role": "user",
                            "content": (
                                f"Тема: {r['skill_title']}\n"
                                f"Задача: {r['statement']}\n"
                                f"{fmt_cue}\n"
                                "Напиши короткий Python-код у блоці ```python ... ```, який виводить точну відповідь."
                            ),
                        },
                    ]
                    prompts.append(format_chat_prompt(runner.tokenizer, msgs, enable_thinking=False))

                batch_comps = runner.generate_batch(
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    n_samples=k_samples,
                )

                new_records: List[Dict[str, Any]] = []
                for r, completions in zip(batch_rows, batch_comps):
                    gold_norm = normalize_answer(str(r["answer"]))
                    verified_codes: List[str] = []
                    rejected_codes: List[str] = []

                    for comp in completions:
                        code = extract_python_code(comp)
                        if not code:
                            continue
                        out_str, err = execute_python_snippet(code)
                        if err is None and out_str is not None:
                            pred_norm = normalize_answer(out_str)
                            if pred_norm == gold_norm and gold_norm != "":
                                verified_codes.append(code)
                            elif pred_norm != "":
                                rejected_codes.append(code)

                    verified_codes.sort(key=_score_verified_code)
                    rec = {
                        "id": str(r["id"]),
                        "skill": str(r["skill"]),
                        "skill_title": str(r["skill_title"]),
                        "statement": str(r["statement"]),
                        "answer": gold_norm,
                        "verified": len(verified_codes) > 0,
                        "chosen_code": verified_codes[0] if verified_codes else "",
                        "rejected_code": rejected_codes[0] if rejected_codes else "",
                        "n_verified_of_k": len(verified_codes),
                    }
                    cached[rec["id"]] = rec
                    new_records.append(rec)

                if cache_p is not None:
                    with open(cache_p, "a", encoding="utf-8") as f:
                        for rec in new_records:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        finally:
            runner.unload()

    ordered = [cached[str(i)] for i in train_split_df["id"] if str(i) in cached]
    out_df = pd.DataFrame(ordered)
    n_ver = int(out_df["verified"].sum()) if len(out_df) else 0
    print(
        f"[Distill]: Verified {n_ver:,}/{len(out_df):,} train_split problems "
        f"({n_ver / max(len(out_df), 1):.1%}) using {teacher_model_id}."
    )
    return out_df
