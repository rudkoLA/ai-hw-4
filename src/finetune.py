"""finetune.py
LoRA SFT, adapter merging (for fast vLLM evaluation), and Hugging Face
release bundle + Model Card generation for UCU AI 2026 HW4.
"""

import gc
import inspect
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd
import torch

from src.prompting import build_messages

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _filter_kwargs_for_callable(cls_or_fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters `kwargs` to only keys accepted by `cls_or_fn.__init__` or callable signature."""
    sig = inspect.signature(cls_or_fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def build_sft_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Converts a verified PAL DataFrame (`statement`, `skill`, `skill_title`, `chosen_code`)
    into conversational prompt/completion records for TRL `SFTTrainer` (enabling
    automatic completion-only loss masking).
    """
    records: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        if "verified" in r and not bool(r["verified"]):
            continue
        code = str(r.get("chosen_code", "")).strip()
        if not code:
            continue
        code_block = f"```python\n{code}\n```" if not code.startswith("```") else code
        prompt_msgs = build_messages(
            statement=str(r["statement"]),
            strategy="tool_use",
            skill=str(r.get("skill", "")),
            skill_title=str(r.get("skill_title", "")),
        )
        records.append(
            {
                "prompt": prompt_msgs,
                "completion": [{"role": "assistant", "content": code_block}],
            }
        )
    return records


def train_lora_sft(
    train_df: pd.DataFrame,
    base_model_id: str = "google/gemma-3-4b-it",
    output_dir: Union[str, Path] = "sft_lora",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    num_train_epochs: int = 3,
    learning_rate: float = 2e-4,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    max_length: int = 1024,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fine-tunes `base_model_id` with bf16 LoRA SFT on verified PAL solutions.

    Returns a summary dict with `adapter_dir`, `train_loss`, and `n_examples`.
    """
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records = build_sft_records(train_df)
    if not records:
        raise ValueError("No verified SFT records available for training.")
    ds = Dataset.from_list(records).shuffle(seed=seed)
    print(f"[LoRA SFT]: Training '{base_model_id}' on {len(ds):,} verified PAL examples -> {out_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if bf16_ok else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        attn_implementation="eager",  # Recommended for Gemma-3 training stability
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=DEFAULT_LORA_TARGET_MODULES,
    )

    sft_cfg_raw: Dict[str, Any] = {
        "output_dir": str(out_path),
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "bf16": bf16_ok,
        "fp16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 25,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "max_length": max_length,
        "max_seq_length": max_length,
        "completion_only_loss": True,
        "report_to": "none",
        "seed": seed,
        "optim": "adamw_torch",
    }
    sft_args = SFTConfig(**_filter_kwargs_for_callable(SFTConfig, sft_cfg_raw))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": ds,
        "peft_config": peft_config,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    trainer = SFTTrainer(**_filter_kwargs_for_callable(SFTTrainer, trainer_kwargs))
    train_result = trainer.train()

    trainer.model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)

    metrics = {
        "adapter_dir": str(out_path),
        "base_model": base_model_id,
        "n_examples": len(ds),
        "train_loss": float(train_result.training_loss),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "epochs": num_train_epochs,
        "learning_rate": learning_rate,
    }
    (out_path / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[LoRA SFT]: Finished! Loss={metrics['train_loss']:.4f} | Saved adapter -> {out_path}")

    del trainer, model
    _clear_cuda()
    return metrics


def merge_lora_for_vllm(
    base_model_id: str,
    adapter_dir: Union[str, Path],
    merged_dir: Union[str, Path],
) -> Path:
    """Merges a PEFT LoRA adapter into full bf16 weights on disk for fast vLLM inference."""
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = Path(merged_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[Merge]: Merging '{adapter_dir}' into '{base_model_id}' -> {out_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(out_path, safe_serialization=True)
    tokenizer.save_pretrained(out_path)

    del merged, peft_model, base_model
    _clear_cuda()
    print(f"[Merge]: Merged model saved -> {out_path}")
    return out_path


def generate_model_card(
    model_name: str,
    base_model_id: str,
    teacher_model_id: str,
    n_verified_train: int,
    results_rows: Sequence[Dict[str, Any]],
    training_cfg: Dict[str, Any],
    hf_username: str = "rudkoLA",
) -> str:
    """Generates a rubric-compliant Hugging Face Model Card (`README.md`)."""
    table_lines = [
        "| Experiment | Method | Val Accuracy (306 rows) | Correct / 306 |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for r in results_rows:
        acc_pct = f"{float(r['accuracy']) * 100:.2f}%"
        table_lines.append(
            f"| {r['name']} | {r['method']} | **{acc_pct}** | {r['correct']} / {r['total']} |"
        )
    results_md = "\n".join(table_lines)

    return f"""---
base_model: {base_model_id}
library_name: peft
language:
  - uk
tags:
  - gemma-3
  - lora
  - math
  - ukrainian
  - pal
  - ucu-ai-2026
license: gemma
---

# {model_name}

LoRA fine-tuned adapter for **{base_model_id}** trained to solve Ukrainian grade-5 math word problems via **Program-Aided Language (PAL)** Python code generation (UCU Artificial Intelligence 2026 — Homework 4).

## Base Model
- **Base model**: `{base_model_id}`
- **Teacher model (verified solutions)**: `{teacher_model_id}`

## Training Data
All training data was built strictly from the 80% fixed stratified `train_split` (1,220 rows, `seed=42`, stratified by `skill`), with **zero overlap** with the 20% fixed validation split (306 rows) or `test.csv`:
- **Execution-verified teacher PAL solutions ({n_verified_train:,} / 1,220 examples)**: `{teacher_model_id}` generated `k=4` candidate Python PAL scripts per `train_split` problem; each script was executed in a restricted sandbox (`math`, `Fraction`, `Decimal`, `ROUND_HALF_UP`, `gcd`, `lcm`) and retained only when its normalized output exactly matched the ground-truth answer.

## Training Setup
- **Hardware**: Google Colab NVIDIA L4 (24 GB VRAM, native `bfloat16`)
- **LoRA config**: `r={training_cfg.get('lora_r', 16)}`, `lora_alpha={training_cfg.get('lora_alpha', 32)}`, `lora_dropout={training_cfg.get('lora_dropout', 0.05)}`, target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- **SFT**: {training_cfg.get('sft_epochs', 3)} epochs, cosine LR `{training_cfg.get('sft_lr', 2e-4)}`, effective batch size `{training_cfg.get('sft_batch_size', 16)}`, completion-only loss masking

## Validation Results (Fixed 306-Problem Stratified Split, `seed=42`)

{results_md}

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base_id = "{base_model_id}"
adapter_id = "{hf_username}/{model_name}"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
```
"""


def prepare_hf_release_bundle(
    adapter_dir: Union[str, Path],
    release_dir: Union[str, Path],
    model_card_md: str,
    zip_output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Packages the winning LoRA adapter, tokenizer, and `README.md` Model Card
    into a clean Hugging Face-ready directory (and optional `.zip` archive for
    Google Drive persistence & offline publishing).
    """
    src = Path(adapter_dir)
    dst = Path(release_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for p in src.iterdir():
        if p.is_file() and not p.name.startswith("checkpoint"):
            shutil.copy2(p, dst / p.name)

    (dst / "README.md").write_text(model_card_md, encoding="utf-8")
    print(f"[HF Release]: Prepared Hugging Face bundle -> {dst} ({len(list(dst.iterdir()))} files)")

    if zip_output_path is not None:
        zp = Path(zip_output_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(dst.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(dst).as_posix())
        print(f"[HF Release]: Packed archive -> {zp} ({zp.stat().st_size / 1e6:.2f} MB)")

    return dst
