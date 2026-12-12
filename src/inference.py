"""inference.py
Batched LLM inference engine supporting vLLM, Unsloth, and Hugging Face Transformers
with Gemma-3 T4 numerical-stability safeguards, self-consistency majority voting,
and resumable JSONL caching for AI HW 4.
"""

import gc
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from tqdm.auto import tqdm

from src.prompting import build_messages, format_chat_prompt, parse_strategy_output

MODEL_REGISTRY: Dict[str, str] = {
    "gemma-3-4b": "google/gemma-3-4b-it",
    "mamaylm-4b": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}

DEFAULT_MAX_NEW_TOKENS: Dict[str, int] = {
    "zero_shot": 32,
    "cot": 512,
    "plan_then_solve": 512,
    "few_shot_cot": 512,
    "tool_use": 384,
}


def _module_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def majority_vote(candidates: Sequence[str]) -> str:
    """Returns the most frequent non-empty canonical answer (ties broken by first seen)."""
    valid = [c for c in candidates if c != ""]
    if not valid:
        return ""
    counts = Counter(valid)
    best_count = max(counts.values())
    for c in valid:
        if counts[c] == best_count:
            return c
    return valid[0]


class LLMRunner:
    """Unified batched generation wrapper for Gemma-3-4B and MamayLM-4B.

    Automatically handles:
      - `vllm` on Ampere+ CUDA GPUs (bfloat16, very fast batched decoding).
      - `unsloth` or `transformers` + 4-bit NF4 (`bnb_4bit_compute_dtype=float32`)
        on T4 GPUs (which lack bfloat16 and overflow in raw float16 on Gemma-3).
      - Clean VRAM teardown via `unload()` when switching models on 16 GB GPUs.
    """

    def __init__(
        self,
        model_id: str,
        backend: str = "auto",
        load_in_4bit: Optional[bool] = None,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 2048,
        seed: int = 42,
    ):
        self.model_id = MODEL_REGISTRY.get(model_id, model_id)
        self.requested_backend = backend
        self.load_in_4bit = load_in_4bit
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.seed = seed

        self.backend: str = ""
        self.tokenizer: Any = None
        self.model: Any = None
        self._load()

    def _select_backend(self) -> str:
        if self.requested_backend != "auto":
            return self.requested_backend

        has_cuda = torch.cuda.is_available()
        bf16_ok = has_cuda and bool(torch.cuda.is_bf16_supported())

        if has_cuda and bf16_ok and _module_available("vllm"):
            return "vllm"
        if has_cuda and not bf16_ok and _module_available("unsloth"):
            return "unsloth"
        return "transformers"

    def _load(self) -> None:
        self.backend = self._select_backend()
        print(f"[LLMRunner]: Loading '{self.model_id}' via backend='{self.backend}'...")

        if self.backend == "vllm":
            os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
            os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
            from transformers import AutoTokenizer
            from vllm import LLM  # type: ignore[import-not-found]

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            dtype = "bfloat16" if bf16_ok else "float32"
            vllm_kwargs: Dict[str, Any] = {
                "model": self.model_id,
                "dtype": dtype,
                "max_model_len": self.max_model_len,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "seed": self.seed,
                "enforce_eager": True,
                "limit_mm_per_prompt": {"image": 0},
                "kernel_config": {"enable_cutedsl_warmup": False},
            }
            for optional_key in ("kernel_config", "limit_mm_per_prompt"):
                try:
                    self.model = LLM(**vllm_kwargs)
                    break
                except TypeError as e:
                    if optional_key in str(e):
                        vllm_kwargs.pop(optional_key, None)
                    else:
                        raise
            else:
                self.model = LLM(**vllm_kwargs)
            print(
                f"[LLMRunner]: vLLM ready (dtype={dtype}, max_model_len={self.max_model_len}, "
                f"in_process=True, text_only=True)."
            )
            return

        if self.backend == "unsloth":
            from unsloth import FastLanguageModel  # type: ignore[import-not-found]

            use_4bit = True if self.load_in_4bit is None else self.load_in_4bit
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_id,
                max_seq_length=self.max_model_len,
                dtype=None,
                load_in_4bit=use_4bit,
            )
            FastLanguageModel.for_inference(self.model)
            self.tokenizer.padding_side = "left"
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"[LLMRunner]: Unsloth ready (load_in_4bit={use_4bit}).")
            return

        # Default: Hugging Face Transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        has_cuda = torch.cuda.is_available()
        bf16_ok = has_cuda and bool(torch.cuda.is_bf16_supported())
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

        model_kwargs: Dict[str, Any] = {}

        if has_cuda:
            # On T4 (no bf16), Gemma-3 overflows in float16 -> use 4-bit NF4 with fp32 compute
            use_4bit = (not bf16_ok) if self.load_in_4bit is None else self.load_in_4bit
            if use_4bit and _module_available("bitsandbytes"):
                from transformers import BitsAndBytesConfig

                compute_dtype = torch.bfloat16 if bf16_ok else torch.float32
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                model_kwargs["device_map"] = "auto"
                print(
                    f"[LLMRunner]: Using 4-bit NF4 quantization "
                    f"(compute_dtype={compute_dtype}) for Gemma-3 stability."
                )
            else:
                torch_dtype = torch.bfloat16 if bf16_ok else torch.float32
                model_kwargs["torch_dtype"] = torch_dtype
                model_kwargs["device_map"] = "auto"
                print(f"[LLMRunner]: Using torch_dtype={torch_dtype} on CUDA.")
        elif has_mps:
            model_kwargs["torch_dtype"] = torch.bfloat16
            model_kwargs["device_map"] = "mps"
            print("[LLMRunner]: Using bfloat16 on Apple Silicon MPS.")
        else:
            model_kwargs["torch_dtype"] = torch.float32
            print("[LLMRunner]: Using float32 on CPU.")

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        self.model.eval()
        print(f"[LLMRunner]: Transformers model '{self.model_id}' ready.")

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        n_samples: int = 1,
    ) -> List[List[str]]:
        """Generates `n_samples` completions for each prompt in `prompts`.

        Returns:
            List of length `len(prompts)`, where each element is a list of `n_samples` strings.
        """
        do_sample = temperature > 0.0 or n_samples > 1
        eff_temp = temperature if do_sample else 0.0

        if self.backend == "vllm":
            from vllm import SamplingParams  # type: ignore[import-not-found]

            params = SamplingParams(
                n=n_samples,
                temperature=eff_temp if do_sample else 0.0,
                top_p=top_p if do_sample else 1.0,
                max_tokens=max_new_tokens,
                seed=self.seed,
            )
            outputs = self.model.generate(prompts, params, use_tqdm=False)
            return [[o.text for o in req.outputs] for req in outputs]

        # Transformers / Unsloth batched generation
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max(512, self.max_model_len - max_new_tokens),
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(eff_temp, 1e-4)
            gen_kwargs["top_p"] = top_p
            gen_kwargs["num_return_sequences"] = n_samples

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[:, input_len:]
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        grouped: List[List[str]] = []
        for i in range(len(prompts)):
            grouped.append(decoded[i * n_samples : (i + 1) * n_samples])
        return grouped

    def unload(self) -> None:
        """Releases GPU memory (including vLLM worker/distributed state) before loading another model."""
        if self.backend == "vllm" and self.model is not None:
            try:
                if hasattr(self.model, "llm_engine") and hasattr(self.model.llm_engine, "engine_core"):
                    self.model.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            try:
                from vllm.distributed.parallel_state import (  # type: ignore[import-not-found]
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )

                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception:
                pass
            if hasattr(self.model, "llm_engine"):
                try:
                    del self.model.llm_engine
                except Exception:
                    pass

        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print(f"[LLMRunner]: Unloaded '{self.model_id}' and cleared cache.")


def _load_jsonl_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    cached: Dict[str, Dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "id" in rec:
                    cached[str(rec["id"])] = rec
            except json.JSONDecodeError:
                continue
    return cached


def run_inference_on_df(
    df: pd.DataFrame,
    runner: LLMRunner,
    strategy: str = "cot",
    cache_path: Optional[Union[str, Path]] = None,
    few_shot_pool: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    n_shots: int = 3,
    batch_size: int = 16,
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    n_samples: int = 1,
    resume: bool = True,
) -> pd.DataFrame:
    """Runs batched LLM inference over `df` with optional resumable JSONL caching.

    Supports greedy decoding (`n_samples=1, temperature=0.0`) as well as
    self-consistency majority voting (`n_samples>1, temperature=0.7`).

    Returns a copy of `df` with added columns:
      - `raw_output`: primary model completion (or first sampled completion)
      - `pred`: canonical extracted/executed answer
      - `parse_source`: `'text'`, `'python_exec'`, `'text_fallback'`, or `'failed'`
    """
    eff_max_tokens = (
        max_new_tokens
        if max_new_tokens is not None
        else DEFAULT_MAX_NEW_TOKENS.get(strategy, 512)
    )

    cache_p = Path(cache_path) if cache_path is not None else None
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        if resume and cache_p.exists():
            cached = _load_jsonl_cache(cache_p)
            if cached:
                print(
                    f"[Cache]: Resuming '{strategy}' from {cache_p} "
                    f"({len(cached):,}/{len(df):,} already cached)."
                )
        elif not resume and cache_p.exists():
            cache_p.unlink()

    pending_rows = [
        row for _, row in df.iterrows() if str(row["id"]) not in cached
    ]

    if pending_rows:
        # For vLLM, larger chunks saturate continuous batching efficiently
        eff_bs = max(batch_size, 64) if runner.backend == "vllm" else batch_size
        pbar = tqdm(
            range(0, len(pending_rows), eff_bs),
            desc=f"{Path(runner.model_id).name} | {strategy}",
        )
        for start in pbar:
            batch_rows = pending_rows[start : start + eff_bs]
            prompts: List[str] = []
            for r in batch_rows:
                msgs = build_messages(
                    statement=str(r["statement"]),
                    strategy=strategy,
                    skill=str(r["skill"]) if "skill" in r else None,
                    skill_title=str(r["skill_title"]) if "skill_title" in r else None,
                    few_shot_pool=few_shot_pool,
                    n_shots=n_shots,
                )
                prompts.append(format_chat_prompt(runner.tokenizer, msgs))

            batch_completions = runner.generate_batch(
                prompts=prompts,
                max_new_tokens=eff_max_tokens,
                temperature=temperature,
                top_p=top_p,
                n_samples=n_samples,
            )

            new_records: List[Dict[str, Any]] = []
            for r, completions in zip(batch_rows, batch_completions):
                sample_preds: List[str] = []
                sample_sources: List[str] = []
                for comp in completions:
                    ans, meta = parse_strategy_output(comp, strategy=strategy)
                    sample_preds.append(ans)
                    sample_sources.append(meta.get("source", "failed"))

                final_pred = (
                    majority_vote(sample_preds) if n_samples > 1 else sample_preds[0]
                )
                rec = {
                    "id": str(r["id"]),
                    "raw_output": completions[0],
                    "pred": final_pred,
                    "parse_source": (
                        "self_consistency" if n_samples > 1 else sample_sources[0]
                    ),
                }
                if n_samples > 1:
                    rec["sample_preds"] = sample_preds
                cached[rec["id"]] = rec
                new_records.append(rec)

            if cache_p is not None:
                with open(cache_p, "a", encoding="utf-8") as f:
                    for rec in new_records:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Assemble aligned output DataFrame
    out_df = df.copy().reset_index(drop=True)
    out_df["raw_output"] = [cached[str(i)]["raw_output"] for i in out_df["id"]]
    out_df["pred"] = [cached[str(i)]["pred"] for i in out_df["id"]]
    out_df["parse_source"] = [cached[str(i)]["parse_source"] for i in out_df["id"]]

    empty_rate = (out_df["pred"].astype(str).str.strip() == "").mean()
    if empty_rate > 0.05:
        print(
            f"[WARNING]: {empty_rate:.1%} of predictions are empty/unparsed for "
            f"{runner.model_id} ({strategy}). Check dtype stability (avoid raw fp16 on T4)!"
        )
    return out_df
