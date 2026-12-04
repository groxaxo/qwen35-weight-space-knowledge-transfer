"""Parse prompted exact outputs without evaluating model-generated text."""

import re
from fractions import Fraction

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+\s*/\s*[0-9]+)\Z")
LATEX_FRACTION = re.compile(r"([+-]?)\\(?:d?frac)\{([+-]?[0-9]+)\}\{([0-9]+)\}\Z")


def normalize(raw, answer_type):
    value = raw.strip().replace("−", "-").replace(",", "")
    value = re.sub(r"(?i)^(?:final\s+)?answer\s*:\s*", "", value)
    while value.startswith(("**", "$", "\\(", "\\[", "\\boxed{")):
        if value.startswith("**") and value.endswith("**"):
            value = value[2:-2].strip()
        elif value.startswith("$") and value.endswith("$"):
            value = value.strip("$").strip()
        elif value.startswith(("\\(", "\\[")) and value.endswith(("\\)", "\\]")):
            value = value[2:-2].strip()
        elif value.startswith("\\boxed{") and value.endswith("}"):
            value = value[7:-1].strip()
        else:
            break
    value = value.removesuffix(".").strip()
    if answer_type == "yes_no":
        return value.upper() if value.upper() in {"YES", "NO"} else None
    if len(value) > 120:
        return None
    latex = LATEX_FRACTION.fullmatch(value)
    if latex:
        sign, numerator, denominator = latex.groups()
        value = f"{sign}{numerator}/{denominator}"
    if not NUMBER.fullmatch(value):
        return None
    try:
        return Fraction(value.replace(" ", ""))
    except (ZeroDivisionError, ValueError):
        return None


def grade(pair):
    row, raw = pair
    expected = normalize(row["expected"], row["answer_type"])
    assert expected is not None, row["id"]
    return {
        "id": row["id"], "kind": row["kind"], "category": row["category"],
        "passed": normalize(raw, row["answer_type"]) == expected, "raw": raw,
    }
