"""Frozen, transparent factual-answer scoring for the v2 transfer study.

This scorer accepts bounded aliases anywhere in a short explanatory answer.
It is not a semantic oracle: mixed, uncertain or explicitly negated answers are
flagged and conservatively fail the automatic score. Review the detailed flags
before interpreting a newly recovered answer as new knowledge.
"""
from __future__ import annotations

import re
import unicodedata

VERSION = "bounded-alias-negation-v2.0"


def normalize_answer(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"[`*_]", "", text)
    return re.sub(r"\s+", " ", text).strip()


normalize = normalize_answer


def _matches(text, label):
    label = normalize_answer(label)
    if not label:
        return []
    return list(re.finditer(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text))


def score_answer(prediction, answers, competitors=None):
    text = normalize_answer(prediction)
    labels = sorted(set(normalize_answer(a) for a in answers if str(a).strip()), key=len, reverse=True)
    hits = [(a, m.start(), m.end()) for a in labels for m in _matches(text, a)]
    flags = []
    if not text:
        flags.append("empty")
    if not hits:
        flags.append("no_gold_alias")
    # Negation immediately attached to the answer cannot count as factual recall.
    negated = []
    for a, start, end in hits:
        left = text[max(0, start - 100):start]
        right = text[end:end + 40]
        clause_left = re.split(r"[.!?;,]", left)[-1]
        if (re.search(r"\b(?:not(?! only)|never|neither|nor|isn't|wasn't|aren't|weren't|rather than|instead of)\b", clause_left)
                or re.match(r"\s+(?:(?:is|was|did|does|has|had)\s+not|isn't|wasn't|didn't|doesn't|(?:is|was)\s+(?:wrong|incorrect|false))\b", right)):
            negated.append(a)
    if negated:
        flags.append("gold_alias_negated")
    if re.search(r"\b(?:i (?:do not|don't) know|cannot determine|can't determine|cannot answer|can't answer|not sure|uncertain|possibly|probably|perhaps|maybe|might be|may be|could be)\b", text):
        flags.append("uncertain_or_abstaining")
    competing = []
    for candidate in competitors or []:
        candidate = normalize_answer(candidate)
        if not candidate or candidate in labels:
            continue
        for m in _matches(text, candidate):
            # A shorter entity wholly inside the gold alias is not a competitor.
            if any(start <= m.start() and m.end() <= end for _, start, end in hits):
                continue
            # Reject only asserted candidates; "X, not Y" has no Y assertion.
            left = text[max(0, m.start() - 30):m.start()]
            if re.search(r"\b(?:not|neither|nor|rather than|instead of)\s+(?:in\s+|at\s+|the\s+)?$", left):
                continue
            competing.append(candidate)
    if hits and competing:
        flags.append("mixed_candidate_answers")
    correct = bool(hits) and not any(f in flags for f in (
        "gold_alias_negated", "uncertain_or_abstaining", "mixed_candidate_answers"))
    return {
        "correct": correct,
        "version": VERSION,
        "matched_aliases": sorted(set(h[0] for h in hits)),
        "competing_aliases": sorted(set(competing)),
        "flags": flags,
        "needs_review": any(f in flags for f in ("gold_alias_negated", "mixed_candidate_answers", "uncertain_or_abstaining")),
    }


def answer_correct(prediction, answers, competitors=None):
    return score_answer(prediction, answers, competitors)["correct"]
