"""evaluation.py
Exact-match accuracy, per-skill accuracy breakdown, typical-error analysis,
comparison visualizations, and Kaggle submission generation/validation for AI HW 4.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.dataset import parse_json_field
from src.normalization import normalize_answer, numeric_values_equal

EXPECTED_TEST_ROWS = 3561


def compute_accuracy(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    normalize: bool = True,
) -> float:
    """Computes exact-match accuracy after canonical normalization."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs y_pred={len(y_pred)}")
    if len(y_true) == 0:
        return 0.0

    correct = 0
    for gt, pr in zip(y_true, y_pred):
        g_norm = normalize_answer(str(gt)) if normalize else str(gt).strip()
        p_norm = normalize_answer(str(pr)) if normalize else str(pr).strip()
        if g_norm != "" and p_norm == g_norm:
            correct += 1
    return correct / len(y_true)


def compute_per_skill_accuracy(
    df: pd.DataFrame,
    pred_col: str = "pred",
    gold_col: str = "answer",
) -> pd.DataFrame:
    """Computes accuracy broken down by `skill` (and `skill_title`), sorted ascending."""
    work = df.copy()
    work["_gold_norm"] = work[gold_col].astype(str).apply(normalize_answer)
    work["_pred_norm"] = work[pred_col].fillna("").astype(str).apply(normalize_answer)
    work["_correct"] = (work["_gold_norm"] != "") & (work["_pred_norm"] == work["_gold_norm"])

    group_cols = ["skill", "skill_title"] if "skill_title" in work.columns else ["skill"]
    summary = (
        work.groupby(group_cols, as_index=False)
        .agg(
            n=("_correct", "size"),
            correct=("_correct", "sum"),
            accuracy=("_correct", "mean"),
        )
        .sort_values(["accuracy", "skill"], ascending=[True, True])
        .reset_index(drop=True)
    )
    return summary


def analyze_errors(
    df: pd.DataFrame,
    pred_col: str = "pred",
    raw_col: Optional[str] = "raw_output",
    gold_col: str = "answer",
) -> Dict[str, Any]:
    """Performs structured error analysis on validation predictions.

    Categorizes each error into:
      - `empty_or_unparsed`: no numeric answer could be extracted
      - `format_mismatch`: numerically equal to gold (e.g. 0.5 vs 1/2), but canonical format differs
      - `typical_error_match`: prediction matches one of the annotated `typical_errors` values
      - `other_math_error`: wrong numeric answer not matching annotated typical errors

    Returns a dict with summary counts/rates, `errors_df`, and `typical_error_counts`.
    """
    records: List[Dict[str, Any]] = []
    typical_hits: List[Dict[str, str]] = []

    n_total = len(df)
    n_correct = 0

    for _, row in df.iterrows():
        gold = normalize_answer(str(row[gold_col]))
        pred = normalize_answer(str(row[pred_col])) if pd.notna(row[pred_col]) else ""

        if gold != "" and pred == gold:
            n_correct += 1
            continue

        # Classify error type
        matched_err_id = ""
        matched_err_expl = ""

        if pred == "":
            category = "empty_or_unparsed"
        elif numeric_values_equal(pred, gold):
            category = "format_mismatch"
        else:
            typical_list = parse_json_field(row.get("typical_errors", "[]"))
            for err in typical_list:
                if isinstance(err, dict):
                    err_val = normalize_answer(str(err.get("value", "")))
                    if err_val != "" and err_val == pred:
                        matched_err_id = str(err.get("id", "unknown"))
                        matched_err_expl = str(err.get("explanation", ""))
                        break
            if matched_err_id:
                category = "typical_error_match"
                typical_hits.append(
                    {
                        "skill": str(row.get("skill", "")),
                        "error_id": matched_err_id,
                        "explanation": matched_err_expl,
                    }
                )
            else:
                category = "other_math_error"

        rec: Dict[str, Any] = {
            "id": str(row.get("id", "")),
            "skill": str(row.get("skill", "")),
            "skill_title": str(row.get("skill_title", "")),
            "statement": str(row.get("statement", "")),
            "gold": gold,
            "pred": pred,
            "error_category": category,
            "matched_typical_error_id": matched_err_id,
            "matched_typical_error_explanation": matched_err_expl,
        }
        if raw_col and raw_col in row:
            rec["raw_output"] = str(row[raw_col])
        records.append(rec)

    errors_df = pd.DataFrame(records)
    n_errors = len(errors_df)
    cat_counts = (
        errors_df["error_category"].value_counts().to_dict()
        if n_errors > 0
        else {}
    )
    typical_counts_df = (
        pd.DataFrame(typical_hits)
        .groupby(["skill", "error_id"], as_index=False)
        .agg(count=("error_id", "size"), explanation=("explanation", "first"))
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
        if typical_hits
        else pd.DataFrame(columns=["skill", "error_id", "count", "explanation"])
    )

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_errors": n_errors,
        "accuracy": n_correct / n_total if n_total else 0.0,
        "category_counts": cat_counts,
        "errors_df": errors_df,
        "typical_error_counts": typical_counts_df,
    }


def plot_model_strategy_comparison(
    summary_df: pd.DataFrame,
    title: str = "Validation Accuracy: Gemma-3-4B vs MamayLM-4B Across Prompting Strategies",
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (10, 5),
) -> plt.Figure:
    """Plots a grouped bar chart of validation accuracy by prompting strategy and model.

    Expects columns: `model`, `strategy`, `accuracy`.
    """
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=summary_df,
        x="strategy",
        y="accuracy",
        hue="model",
        ax=ax,
        palette="viridis",
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9, labels=[
            f"{v * 100:.1f}%" for v in container.datavalues
        ])

    # Reference baselines from course overview
    ax.axhline(0.811, color="#555555", linestyle="--", linewidth=1, alpha=0.7, label="Ref Gemma-3 CoT (81.1%)")
    ax.axhline(0.843, color="#2a7f62", linestyle=":", linewidth=1.2, alpha=0.8, label="Ref MamayLM CoT (84.3%)")
    ax.axhline(0.975, color="#c0392b", linestyle="-.", linewidth=1.2, alpha=0.8, label="Ref Qwen3-4B (97.5%)")

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Exact-Match Accuracy")
    ax.set_xlabel("Prompting Strategy")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    plt.tight_layout()

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=250, bbox_inches="tight")
        print(f"[Plot]: Saved comparison chart -> {p}")
    return fig


def plot_per_skill_heatmap(
    skill_pivot_df: pd.DataFrame,
    title: str = "Per-Skill Validation Accuracy Across Models & Strategies",
    save_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[int, int] = (11, 10),
) -> plt.Figure:
    """Plots a heatmap of per-skill accuracies (rows=skills, cols=model/strategy)."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        skill_pivot_df * 100.0,
        annot=True,
        fmt=".0f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.4,
        cbar_kws={"label": "Accuracy (%)"},
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Model / Strategy")
    ax.set_ylabel("Skill")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=250, bbox_inches="tight")
        print(f"[Plot]: Saved per-skill heatmap -> {p}")
    return fig


def generate_submission(
    test_ids: Sequence[str],
    predictions: Sequence[Any],
    output_path: Union[str, Path] = "submission.csv",
    sample_sub_path: Optional[Union[str, Path]] = None,
    fallback_value: str = "0",
) -> pd.DataFrame:
    """Generates a Kaggle submission CSV conforming strictly to HW4 rules:
      1. Exact columns: `id`, `answer`
      2. Canonical numeric format (dot decimals, reduced fractions, no spaces/units)
      3. Empty predictions replaced with `fallback_value` ('0')
      4. Aligned with `sample_submission.csv` ID order, no index column
    """
    clean_answers: List[str] = []
    n_fallback = 0
    for pred in predictions:
        norm = normalize_answer("" if pd.isna(pred) else str(pred))
        if norm == "":
            norm = fallback_value
            n_fallback += 1
        clean_answers.append(norm)

    sub_df = pd.DataFrame({"id": [str(x) for x in test_ids], "answer": clean_answers})

    if sample_sub_path is not None and Path(sample_sub_path).exists():
        sample_df = pd.read_csv(sample_sub_path, dtype={"id": str})
        sub_df = sample_df[["id"]].merge(sub_df, on="id", how="left")
        missing = sub_df["answer"].isna().sum()
        if missing > 0:
            raise ValueError(f"Missing predictions for {missing} test IDs!")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_p, index=False)
    print(
        f"[Submission]: Saved {out_p} ({len(sub_df):,} rows, "
        f"{n_fallback} empty outputs filled with '{fallback_value}')"
    )
    return sub_df


def validate_submission_file(
    submission_path: Union[str, Path],
    sample_sub_path: Optional[Union[str, Path]] = None,
    expected_rows: int = EXPECTED_TEST_ROWS,
) -> bool:
    """Validates that a HW4 submission CSV satisfies all competition constraints."""
    p = Path(submission_path)
    if not p.exists():
        print(f"[Validation ERROR]: File not found: {p}")
        return False

    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    valid = True

    if list(df.columns) != ["id", "answer"]:
        print(f"[Validation ERROR]: Columns must be ['id', 'answer'], got {list(df.columns)}")
        valid = False

    if len(df) != expected_rows:
        print(f"[Validation ERROR]: Expected {expected_rows} rows, got {len(df)}")
        valid = False

    if df["id"].nunique() != len(df):
        print("[Validation ERROR]: Duplicate IDs detected")
        valid = False

    empty_mask = df["answer"].str.strip() == ""
    if empty_mask.any():
        print(f"[Validation ERROR]: {empty_mask.sum()} empty answers found")
        valid = False

    # Check canonical format compliance on every row
    bad_rows = [
        (r["id"], r["answer"])
        for _, r in df.iterrows()
        if normalize_answer(r["answer"]) != r["answer"]
    ]
    if bad_rows:
        print(
            f"[Validation ERROR]: {len(bad_rows)} answers are not in canonical format. "
            f"Examples: {bad_rows[:5]}"
        )
        valid = False

    if sample_sub_path is not None and Path(sample_sub_path).exists():
        sample_df = pd.read_csv(sample_sub_path, dtype=str)
        if list(df["id"]) != list(sample_df["id"]):
            print("[Validation ERROR]: ID ordering does not match sample_submission.csv")
            valid = False

    if valid:
        print(f"[Validation PASS]: {p} is 100% valid ({len(df):,} rows)!")
    return valid
