"""normalization.py
Canonical answer extraction and normalization for UCU AI 2026 HW4.

Canonical competition format:
  - Integer without spaces or separators: 1220
  - Decimal with a dot, no trailing zeros: 17.7 (not 17,7 or 17.70)
  - Fraction a/b in lowest terms: 9/10 (not 18/20; if b == 1 -> integer a)
"""

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional


# Match LaTeX \frac{a}{b} or \dfrac{a}{b} or \tfrac{a}{b}
_LATEX_FRAC_RE = re.compile(
    r"\\[dt]?frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}"
)
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]+)\}")

# Match explicit answer marker (Ukrainian & English fallbacks)
_ANSWER_MARKER_RE = re.compile(
    r"(?:відповідь|answer|результат)\s*[:：\-—=]\s*([^\n]+)",
    re.IGNORECASE,
)

# Match a standalone fraction or number (allowing spaces as thousands separators
# like "1 220" or "12 345,67" and Ukrainian decimal comma)
_TOKEN_RE = re.compile(
    r"(?:"
    r"-?\s*\d+\s*/\s*\d+"  # fraction a/b
    r"|"
    r"-?\s*\d{1,3}(?:[\s\u00a0\u202f]\d{3})+(?:[.,]\d+)?"  # spaced integer/decimal e.g. 1 220 or 1 220,5
    r"|"
    r"-?\s*\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?"  # standard integer/decimal (with optional scientific notation)
    r")"
)


def _replace_latex_fractions(text: str) -> str:
    """Converts \\frac{a}{b} into a/b."""
    return _LATEX_FRAC_RE.sub(r"\1/\2", text)


def _strip_formatting(text: str) -> str:
    """Removes markdown bold/italic, dollar signs, unicode minus, and extra whitespace."""
    s = text.replace("\u2212", "-").replace("–", "-").replace("—", "-")
    s = s.replace("\u00a0", " ").replace("\u202f", " ")
    s = s.replace("**", "").replace("__", "").replace("`", "").replace("$", "")
    s = _replace_latex_fractions(s)
    return s.strip()


def normalize_answer(raw: Optional[str]) -> str:
    """Normalizes a candidate numeric string into competition canonical format.

    Returns "" if the string cannot be parsed as a valid integer, decimal, or fraction.
    """
    if raw is None:
        return ""
    s = _strip_formatting(str(raw))
    if not s:
        return ""

    # If wrapped in \boxed{...}, unwrap it
    boxed = _BOXED_RE.search(s)
    if boxed:
        s = boxed.group(1).strip()

    # If there's an equation like "x = 42" or "S = 16 см²", keep right-hand side of last '='
    if "=" in s:
        s = s.split("=")[-1].strip()

    # Extract the first numeric token from this answer span (units follow the number)
    m = _TOKEN_RE.search(s)
    if not m:
        return ""
    token = m.group(0).strip()

    # Remove internal whitespace (e.g. "1 220" -> "1220", "3 / 4" -> "3/4", "- 5" -> "-5")
    token = re.sub(r"[\s\u00a0\u202f]+", "", token)

    # Case 1: Fraction a/b
    if "/" in token:
        parts = token.split("/")
        if len(parts) != 2:
            return ""
        try:
            num = int(parts[0])
            den = int(parts[1])
            if den == 0:
                return ""
            frac = Fraction(num, den)
            if frac.denominator == 1:
                return str(frac.numerator)
            return f"{frac.numerator}/{frac.denominator}"
        except (ValueError, ZeroDivisionError):
            return ""

    # Case 2: Integer or Decimal (Ukrainian comma -> dot)
    # Note: In Ukrainian math, comma is the decimal separator (e.g., 1,012 = 1.012).
    if "," in token and "." not in token:
        token = token.replace(",", ".")
    elif "," in token and "." in token:
        # Rare mixed formatting; remove commas if dot appears after comma
        if token.rfind(".") > token.rfind(","):
            token = token.replace(",", "")
        else:
            token = token.replace(".", "").replace(",", ".")

    try:
        dec = Decimal(token)
    except InvalidOperation:
        return ""

    if not dec.is_finite():
        return ""

    # Normalize negative zero
    if dec == 0:
        return "0"

    # Format without scientific notation and strip trailing zeros
    s_norm = format(dec.normalize(), "f")
    if "." in s_norm:
        # Clean IEEE-754 binary float drift (e.g. 69.53999999999999 -> 69.54)
        frac_part = s_norm.split(".", 1)[1]
        if len(frac_part) >= 10:
            try:
                dec = Decimal(f"{float(dec):.12g}")
                s_norm = format(dec.normalize(), "f")
            except (InvalidOperation, ValueError, OverflowError):
                pass
        if "." in s_norm:
            s_norm = s_norm.rstrip("0").rstrip(".")
    if s_norm in ("", "-0"):
        return "0"
    return s_norm


def extract_answer(text: Optional[str]) -> str:
    """Extracts and normalizes the final numeric answer from a model's completion.

    Priority order:
    1. Last explicit `Відповідь: <...>` (or `Answer: <...>`) line.
    2. Last `\\boxed{...}` expression.
    3. Last numeric/fraction token in the final non-empty lines of the response.
    """
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    cleaned = _strip_formatting(raw)

    # 1. Explicit answer marker (take the last match in case model self-corrects)
    matches = list(_ANSWER_MARKER_RE.finditer(cleaned))
    if matches:
        for m in reversed(matches):
            cand = normalize_answer(m.group(1))
            if cand != "":
                return cand

    # 2. LaTeX \boxed{...}
    boxed_matches = list(_BOXED_RE.finditer(raw))
    if boxed_matches:
        for m in reversed(boxed_matches):
            cand = normalize_answer(m.group(1))
            if cand != "":
                return cand

    # 3. Fallback: scan lines from the bottom for any numeric/fraction token
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        tokens = _TOKEN_RE.findall(ln)
        if tokens:
            cand = normalize_answer(tokens[-1])
            if cand != "":
                return cand

    return ""


def numeric_values_equal(pred: str, gold: str, tol: float = 1e-9) -> bool:
    """Checks whether two canonical strings represent the same mathematical value
    (e.g., '0.5' and '1/2'). Used strictly for error diagnostics, NOT competition scoring.
    """
    if not pred or not gold:
        return False
    if pred == gold:
        return True
    try:
        v1 = Fraction(pred)
        v2 = Fraction(gold)
        return v1 == v2
    except (ValueError, ZeroDivisionError):
        try:
            return abs(float(pred) - float(gold)) <= tol
        except ValueError:
            return False
