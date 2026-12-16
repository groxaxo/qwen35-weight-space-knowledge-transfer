"""Model-independent answer extraction. No reference answer or question text is used."""
import re
from collections import Counter

def normalize(raw, form):
    if not isinstance(raw, str):
        return None
    s = raw.strip().replace("−", "-").replace("**", "").strip(" \t\n`$*").rstrip(".").strip()
    s = s.removeprefix(r"\(").removesuffix(r"\)").strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[7:-1].strip()
    if form == "int":
        if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)", s) and len(s) < 64:
            return str(int(s.replace(",", "")))
    elif form == "coords":
        m = re.fullmatch(r"[\[(]?\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*[\])]?", s)
        if m and len(s) < 100:
            return f"{int(m[1])},{int(m[2])}"
    elif form == "letters":
        if re.fullmatch(r"[A-Za-z](?:[ ,\-]*[A-Za-z])*", s):
            return re.sub(r"[ ,\-]", "", s).upper()
    elif form in ("yesno", "bool", "valid"):
        options = {"yesno": ("yes","no"), "bool": ("true","false"), "valid": ("valid","invalid")}
        if s.casefold() in options[form]:
            return s.casefold()
    elif form == "words":
        s = s.replace("’", "'")
        if re.fullmatch(r"[A-Za-z'-]+(?:[\s,]+[A-Za-z'-]+)*", s):
            return " ".join(re.split(r"[\s,]+", s.casefold()))
    elif form == "brackets":
        s = "".join(s.split())
        if s and set(s) <= set("]})>"):
            return s
    else:
        raise ValueError(form)
    return None

def extract(text, form, finish, strict=False):
    if finish != "stop":
        return None
    lines = [s.strip() for s in text.splitlines() if s.strip() and s.strip() != "```"]
    if not lines:
        return None
    last = lines[-1].replace("**", "")
    m = re.fullmatch(r"(?i)final\s+answer\s*:\s*(.*)", last)
    if m:
        return normalize(m[1], form)
    if strict:
        return None
    if len(lines) >= 2 and re.fullmatch(r"(?i)final\s+answer\s*:", lines[-2].replace("**","")):
        return normalize(last, form)
    # Accept an unambiguous standalone answer on the last line. Never mine the derivation.
    return normalize(re.sub(r"(?i)^answer\s*:\s*", "", last), form)

def vote(answers):
    counts = Counter(x for x in answers if x is not None)
    return max(counts, key=counts.get) if counts else None
