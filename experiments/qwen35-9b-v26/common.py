"""Exact answer parsing and portable receipt helpers for V26."""
from fractions import Fraction
from hashlib import file_digest
import json
import re

MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PARENT_REPO = "groxaxo/Qwen3.5-9B-V21-Reasoning-Adapter"
PARENT_REV = "a02800aa49f5798f73d7be970fb4ec4e6ff59cb0"
PARENT_FILE = "reasoning_v2/v21/run/solver_steps/v21_solver_steps.safetensors"
PARENT_SHA = "d52668e0b33b9e7add807cb785abd412822b99e6c1d418d9bfaf43f6b1488a53"
FAMILIES = ("scheduling", "transfers", "fractions", "linear_system")
FINAL = re.compile(r"(?im)^\s*\**(?:final\s+)?answer\s*:\s*\**([^\n]+)")
COMPACT = ("Work through the calculation in a few short steps. Put only the exact result after "
           "Final answer: on the last line.")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if immutable and path.is_file():
        if path.read_text() != value:
            raise ValueError(f"Frozen inputs differ: {path}")
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(value)
    tmp.replace(path)


def boxed(text):
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        start = match.end()
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{" and (i == 0 or text[i - 1] != "\\"):
                depth += 1
            elif text[i] == "}" and (i == 0 or text[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return text[start:i].strip()
    return None


def final_answer(text, hit_cap=False):
    match = re.findall(r"(?im)^\s*(?:\*\*)?final\s+answer\s*:\s*(?:\*\*)?([^\n]*)", text)
    if match and match[-1].strip():
        last = match[-1].strip().strip(" *")
        return boxed(last) or last
    found = boxed(text)
    if found is not None:
        return found
    if not hit_cap:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines and re.fullmatch(r"[+-]?[0-9]+(?:[/.][0-9]+)?[.]?", lines[-1]):
            return lines[-1].rstrip(".")
    return None


def wrapper_answer(text):
    matches = FINAL.findall(text)
    if not matches:
        return None
    value = matches[-1].strip(" .*`$").replace("−", "-")
    for wrapper in (r"\(", r"\)", r"\[", r"\]", " "):
        value = value.replace(wrapper, "")
    for macro in (r"\boxed", r"\fbox"):
        if value.startswith(macro+"{") and value.endswith("}"):
            value = value[len(macro)+1:-1]
    grouped = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    latex = re.fullmatch(rf"(-?)\\(?:[dt]?frac)\{{([+-]?{grouped})\}}\{{({grouped})\}}", value)
    if latex:
        value = f"{latex[1]}{latex[2]}/{latex[3]}"
    if re.fullmatch(rf"[+-]?{grouped}(?:/{grouped}|\.\d+)?", value):
        try:
            return Fraction(value.replace(",", ""))
        except (ValueError, ZeroDivisionError):
            return None
    return None
