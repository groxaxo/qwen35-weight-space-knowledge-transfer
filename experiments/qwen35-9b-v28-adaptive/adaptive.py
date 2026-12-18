"""V28 follow-up: routing uses only already-observed attempt records."""
import sys
from pathlib import Path
BASE = Path(__file__).resolve().parent.parent / "qwen35-9b-v28"
sys.path.insert(0, str(BASE))
from consensus import choose, resolved, check_policy
from grade import vote, extract
from design import LIMIT

POLICIES = ("single", "fixed3", "conditional3", "retry_parseable", "adaptive")
GRID = (0, 128, 256, 512, 768, 1024, 1536, 2048)

def gate(record, threshold):
    # A formatting/length heuristic, NOT calibrated model confidence.
    return (record["answer"] is not None and
            record["strict_answer"] == record["answer"] and
            0 < record["tokens"] <= threshold)

def route(policy, records, threshold):
    """Return next draw index or None. Decisions never inspect later draws/gold."""
    n = len(records)
    if n == 0:
        return 0
    if n >= 3 or policy == "single":
        return None
    a = records[0]["answer"]
    if policy == "fixed3":
        return n
    if policy == "retry_parseable":
        return None if any(r["answer"] is not None for r in records) else n
    if policy not in ("conditional3", "adaptive"):
        raise ValueError(policy)
    if n == 1:
        return None if policy == "adaptive" and gate(records[0], threshold) else 1
    return None if resolved(a, records[1]["answer"]) is not None else 2

def decision(policy, records, threshold):
    if any(route(policy, records[:i], threshold) != i for i in range(len(records))):
        raise ValueError("trace contains an unnecessary or out-of-order draw")
    if not records or route(policy, records, threshold) is not None:
        raise ValueError("incomplete policy trace")
    answers = [r["answer"] for r in records]
    if policy == "retry_parseable":
        return next((a for a in answers if a is not None), None)
    if len(answers) == 1:
        return answers[0]
    if policy in ("conditional3", "adaptive"):
        # Directly reuse V28's original chooser and tie semantics.
        return choose(answers.__getitem__)
    return vote(answers)

def execute(policy, get_attempt, threshold):
    records = []
    while (i := route(policy, records, threshold)) is not None:
        records.append(get_attempt(i))
    return decision(policy, records, threshold), records

def record(text, form, finish, tokens, prompts):
    return dict(text=text, finish=finish, tokens=tokens, prompts=prompts,
                answer=extract(text, form, finish),
                strict_answer=extract(text, form, finish, strict=True))
