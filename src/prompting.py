"""prompting.py
Prompting strategies and safe Python tool-execution sandbox (PAL) for
Ukrainian grade-5 math word problems (UCU AI 2026 HW4).

Supported strategies:
  1. `zero_shot`     - Direct Ukrainian prompt requesting canonical `Відповідь: <число>`.
  2. `cot`           - Ukrainian Chain-of-Thought step-by-step reasoning.
  3. `few_shot_cot`  - Skill-matched few-shot demonstrations from `train_split` (leak-free).
  4. `tool_use`      - Program-Aided Language Model (PAL): model writes Python code
                       executed in a restricted sandbox (`math`, `Fraction`, `Decimal`).
  5. `plan_then_solve` - Explicit two-phase plan + execution Ukrainian prompt.
"""

import ast
import io
import math
import re
import signal
from contextlib import redirect_stdout
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

from src.normalization import extract_answer, normalize_answer

FORMAT_RULES_UK = (
    "Правила запису відповіді:\n"
    "- ціле число без пробілів і одиниць вимірювання (наприклад: 1220);\n"
    "- десятковий дріб через крапку без зайвих нулів (наприклад: 17.7, а не 17,7 або 17.70);\n"
    "- звичайний дріб у нескоротному вигляді a/b (наприклад: 9/10).\n"
    "Останній рядок твоєї відповіді має мати точний формат:\n"
    "Відповідь: <число>"
)

SYSTEM_PROMPT_UK = (
    "Ти — уважний вчитель математики 5 класу. Ти розв'язуєш шкільні задачі "
    "українською мовою точно й без арифметичних помилок."
)

SYSTEM_PROMPT_TOOL_UK = (
    "Ти — вчитель математики та програміст на Python. "
    "Щоб уникнути арифметичних помилок, розв'язуй математичні задачі, "
    "написавши короткий скрипт на Python у блоці ```python ... ```, "
    "який виводить (print) точну числову відповідь.\n"
    "Доступні вбудовані об'єкти: math, gcd, lcm, Fraction, Decimal.\n"
    "Правила формату виводу:\n"
    "- для цілих чисел виводь ціле число (int);\n"
    "- для десяткових дробів виводь десятковий дріб через крапку (без зайвих нулів);\n"
    "- якщо у задачі питають звичайний дріб або дробову частину, використовуй Fraction(a, b) і виводь його як f'{f.numerator}/{f.denominator}'.\n"
    "Не виводь одиниць вимірювання чи зайвого тексту — лише саме число."
)

PROMPT_STRATEGIES = (
    "zero_shot",
    "cot",
    "few_shot_cot",
    "tool_use",
    "plan_then_solve",
)


def build_messages(
    statement: str,
    strategy: str = "cot",
    skill: Optional[str] = None,
    skill_title: Optional[str] = None,
    few_shot_pool: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    n_shots: int = 3,
) -> List[Dict[str, str]]:
    """Builds chat messages (`[{"role": ..., "content": ...}]`) for a problem."""
    if strategy not in PROMPT_STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Choose from {PROMPT_STRATEGIES}."
        )

    topic_line = f"Тема: {skill_title}\n" if skill_title else ""

    if strategy == "zero_shot":
        user_msg = (
            f"{topic_line}"
            f"Задача: {statement}\n\n"
            "Дай одразу лише остаточну числову відповідь без пояснень.\n"
            f"{FORMAT_RULES_UK}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_UK},
            {"role": "user", "content": user_msg},
        ]

    if strategy == "cot":
        user_msg = (
            f"{topic_line}"
            f"Задача: {statement}\n\n"
            "Розв'яжи задачу покроково, уважно перевіряючи кожну арифметичну дію. "
            "Наприкінці запиши остаточну відповідь.\n"
            f"{FORMAT_RULES_UK}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_UK},
            {"role": "user", "content": user_msg},
        ]

    if strategy == "plan_then_solve":
        user_msg = (
            f"{topic_line}"
            f"Задача: {statement}\n\n"
            "Виконай два кроки:\n"
            "1. План: коротко сформулюй, які дії й у якому порядку потрібно виконати.\n"
            "2. Обчислення: акуратно виконай кожну дію по кроках і перевір результат.\n"
            f"{FORMAT_RULES_UK}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_UK},
            {"role": "user", "content": user_msg},
        ]

    if strategy == "few_shot_cot":
        examples: List[Dict[str, Any]] = []
        if few_shot_pool and skill and skill in few_shot_pool:
            examples = few_shot_pool[skill][:n_shots]

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": f"{SYSTEM_PROMPT_UK}\n\n{FORMAT_RULES_UK}",
            }
        ]

        for ex in examples:
            ex_topic = f"Тема: {ex['skill_title']}\n" if ex.get("skill_title") else ""
            ex_user = (
                f"{ex_topic}"
                f"Задача: {ex['statement']}\n"
                "Розв'яжи задачу покроково і запиши остаточну відповідь."
            )
            hints = ex.get("hints") or []
            steps = ex.get("steps") or []
            reasoning_lines: List[str] = []
            if hints:
                reasoning_lines.append("Міркування: " + " ".join(str(h) for h in hints[:2]))
            if steps:
                reasoning_lines.append("Проміжні кроки: " + ", ".join(str(s) for s in steps))
            reasoning_lines.append(f"Відповідь: {ex['answer']}")
            ex_assistant = "\n".join(reasoning_lines)

            messages.append({"role": "user", "content": ex_user})
            messages.append({"role": "assistant", "content": ex_assistant})

        target_user = (
            f"{topic_line}"
            f"Задача: {statement}\n"
            "Розв'яжи задачу покроково і запиши остаточну відповідь."
        )
        messages.append({"role": "user", "content": target_user})
        return messages

    # strategy == "tool_use" (PAL)
    tool_examples = [
        (
            "Задача: Обчисли: 4875 + 2648",
            "```python\nans = 4875 + 2648\nprint(ans)\n```",
        ),
        (
            "Задача: Запиши неправильний дріб 25/4 мішаним числом. Яка в нього дробова частина?",
            "```python\nfrac = Fraction(25 % 4, 4)\nprint(f'{frac.numerator}/{frac.denominator}')\n```",
        ),
        (
            "Задача: Обчисли: 12,5 - 3,75",
            "```python\nans = Decimal('12.5') - Decimal('3.75')\nprint(ans)\n```",
        ),
    ]
    messages = [{"role": "system", "content": SYSTEM_PROMPT_TOOL_UK}]
    for ex_q, ex_a in tool_examples:
        messages.append({"role": "user", "content": ex_q})
        messages.append({"role": "assistant", "content": ex_a})

    messages.append(
        {
            "role": "user",
            "content": (
                f"{topic_line}"
                f"Задача: {statement}\n"
                "Напиши короткий код на Python у блоці ```python ... ```, "
                "який обчислює і виводить (print) точну відповідь."
            ),
        }
    )
    return messages


def build_pal_sft_messages(
    statement: str,
    code_solution: str,
    skill_title: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Builds full chat messages (prompt + assistant completion) matching the
    exact `tool_use` inference prompt format for zero train/inference drift.
    """
    prompt_msgs = build_messages(
        statement=statement,
        strategy="tool_use",
        skill_title=skill_title,
    )
    code_clean = code_solution.strip()
    if not code_clean.startswith("```"):
        code_clean = f"```python\n{code_clean}\n```"
    return prompt_msgs + [{"role": "assistant", "content": code_clean}]


def format_chat_prompt(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    enable_thinking: Optional[bool] = False,
) -> str:
    """Applies the model's chat template safely, disabling thinking mode for Qwen3
    when supported, and falling back to merging system into the first user message
    if a tokenizer does not accept the `system` role.
    """
    extra_kwargs: Dict[str, Any] = {}
    if enable_thinking is not None:
        extra_kwargs["enable_thinking"] = enable_thinking

    for kwargs in (extra_kwargs, {}):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except TypeError:
            continue
        except Exception:
            break

    merged: List[Dict[str, str]] = []
    sys_prefix = ""
    for msg in messages:
        if msg["role"] == "system":
            sys_prefix = (sys_prefix + "\n" + msg["content"]).strip()
        else:
            content = msg["content"]
            if sys_prefix and msg["role"] == "user":
                content = f"{sys_prefix}\n\n{content}"
                sys_prefix = ""
            merged.append({"role": msg["role"], "content": content})
    return tokenizer.apply_chat_template(
        merged,
        tokenize=False,
        add_generation_prompt=True,
    )


# ---------------------------------------------------------------------------
# Safe Python Tool-Execution Sandbox (for PAL / `tool_use` strategy)
# ---------------------------------------------------------------------------

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_ALLOWED_IMPORTS = {"math", "fractions", "decimal"}

_SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "format": format,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def _safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    """Restricted __import__ permitting only math, fractions, and decimal."""
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Import of '{name}' is blocked in math sandbox.")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _is_ast_safe(code: str) -> Tuple[bool, str]:
    """Static AST check rejecting dunder attribute access and forbidden imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    return False, f"Blocked import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_IMPORTS:
                return False, f"Blocked from-import: {node.module}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"Blocked dunder attribute: {node.attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, f"Blocked dunder name: {node.id}"
    return True, ""


def extract_python_code(text: str) -> str:
    """Extracts the last fenced Python code block from model output."""
    if not text:
        return ""
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return ""


def execute_python_snippet(code: str, timeout_sec: int = 2) -> Tuple[Optional[str], Optional[str]]:
    """Executes a model-generated math Python snippet in a restricted sandbox.

    Returns:
        (stdout_or_result_str, error_str)
    """
    if not code or not code.strip():
        return None, "No code block found"

    ok, reason = _is_ast_safe(code)
    if not ok:
        return None, reason

    builtins_map = dict(_SAFE_BUILTINS)
    builtins_map["__import__"] = _safe_import

    env: Dict[str, Any] = {
        "__builtins__": builtins_map,
        "math": math,
        "gcd": math.gcd,
        "lcm": math.lcm,
        "Fraction": Fraction,
        "Decimal": Decimal,
        "ROUND_HALF_UP": ROUND_HALF_UP,
    }

    stdout_buf = io.StringIO()

    def _timeout_handler(signum: int, frame: Any) -> None:
        raise TimeoutError("Code execution timed out")

    use_alarm = hasattr(signal, "SIGALRM")
    old_handler = None
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(timeout_sec)

        with redirect_stdout(stdout_buf):
            exec(compile(code, "<pal_math>", "exec"), env, env)

        output = stdout_buf.getvalue().strip()
        if output:
            # Take last non-empty printed line
            lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
            return lines[-1], None

        # Fallback: check common variable names if model forgot print()
        for var in ("answer", "ans", "result", "res"):
            if var in env and env[var] is not None:
                val = env[var]
                if isinstance(val, Fraction):
                    return (
                        str(val.numerator)
                        if val.denominator == 1
                        else f"{val.numerator}/{val.denominator}"
                    ), None
                return str(val), None

        return None, "Code ran but produced no output"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def parse_strategy_output(raw_output: str, strategy: str) -> Tuple[str, Dict[str, Any]]:
    """Parses a raw model completion into a canonical answer according to strategy.

    For `tool_use`, executes the generated Python block first and falls back to
    text extraction if execution fails or yields no valid number.
    """
    meta: Dict[str, Any] = {}

    if strategy == "tool_use":
        code = extract_python_code(raw_output)
        meta["code"] = code
        if code:
            exec_out, exec_err = execute_python_snippet(code)
            meta["exec_out"] = exec_out
            meta["exec_err"] = exec_err
            if exec_out is not None:
                norm = normalize_answer(exec_out)
                if norm != "":
                    meta["source"] = "python_exec"
                    return norm, meta

        # Fallback to text answer extraction
        fallback = extract_answer(raw_output)
        meta["source"] = "text_fallback" if fallback else "failed"
        return fallback, meta

    ans = extract_answer(raw_output)
    meta["source"] = "text" if ans else "failed"
    return ans, meta
