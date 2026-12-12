"""dataset.py
Fixed stratified train/validation splitting (by skill), JSON metadata parsing
for hints/steps/typical_errors, and leak-free skill-matched few-shot retrieval
for AI HW 4.
"""

import json
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_json_field(raw: Any) -> List[Any]:
    """Safely parses a JSON-encoded list field (steps, hints, typical_errors)."""
    if isinstance(raw, list):
        return raw
    if pd.isna(raw) or not str(raw).strip():
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def attach_parsed_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of df with parsed Python lists for steps, hints, typical_errors."""
    out = df.copy()
    for col in ("steps", "hints", "typical_errors"):
        if col in out.columns:
            out[f"{col}_parsed"] = out[col].apply(parse_json_field)
    return out


def create_fixed_split(
    df: pd.DataFrame,
    val_size: Union[int, float] = 0.2,
    seed: int = 42,
    stratify_col: str = "skill",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Creates a strictly reproducible train/validation split stratified by `skill`.

    Use this exact split (seed=42, val_size=0.2 -> ~1,220 train / 306 val) across
    all parts of the homework (prompting, fine-tuning, distillation, etc.) so
    every result is directly comparable with zero data leakage.

    Returns:
        (train_split_df, val_split_df)
    """
    df_clean = df.copy().reset_index(drop=True)
    strat = df_clean[stratify_col] if stratify_col in df_clean.columns else None

    train_split, val_split = train_test_split(
        df_clean,
        test_size=val_size,
        random_state=seed,
        stratify=strat,
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    n_skills_tr = train_split[stratify_col].nunique() if stratify_col in df_clean.columns else 0
    n_skills_va = val_split[stratify_col].nunique() if stratify_col in df_clean.columns else 0
    print(
        f"[Dataset Split]: Train: {len(train_split):,} rows ({n_skills_tr} skills) | "
        f"Validation: {len(val_split):,} rows ({n_skills_va} skills) | Seed={seed}"
    )
    return train_split, val_split


def build_few_shot_pool(
    train_split_df: pd.DataFrame,
    n_shots: int = 3,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Builds a deterministic pool of `n_shots` exemplar problems per skill
    drawn strictly from `train_split_df` (never from validation or test).

    For skills with both fraction and integer/decimal answers (e.g. F-MIXED, D-MUL10),
    prefers diversity in answer format when selecting exemplars.
    """
    pool: Dict[str, List[Dict[str, Any]]] = {}

    for skill, grp in train_split_df.groupby("skill", sort=True):
        grp_shuf = grp.sample(frac=1.0, random_state=seed).reset_index(drop=True)

        # Prefer format diversity (int / decimal / fraction) if available
        selected_indices: List[int] = []
        seen_formats = set()
        for idx, row in grp_shuf.iterrows():
            ans = str(row["answer"]).strip()
            fmt = "frac" if "/" in ans else ("dec" if "." in ans else "int")
            if fmt not in seen_formats:
                selected_indices.append(idx)
                seen_formats.add(fmt)
            if len(selected_indices) >= n_shots:
                break

        for idx in range(len(grp_shuf)):
            if len(selected_indices) >= n_shots:
                break
            if idx not in selected_indices:
                selected_indices.append(idx)

        examples: List[Dict[str, Any]] = []
        for idx in selected_indices[:n_shots]:
            row = grp_shuf.iloc[idx]
            examples.append(
                {
                    "id": str(row["id"]),
                    "skill": str(row["skill"]),
                    "skill_title": str(row["skill_title"]),
                    "statement": str(row["statement"]),
                    "answer": str(row["answer"]).strip(),
                    "hints": parse_json_field(row.get("hints", "[]")),
                    "steps": parse_json_field(row.get("steps", "[]")),
                }
            )
        pool[str(skill)] = examples

    return pool
