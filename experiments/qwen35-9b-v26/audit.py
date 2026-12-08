"""Audit token budgets and matched calculator effects after generation."""
from fractions import Fraction
from statistics import median

from runtime import paired
from common import read, save, sha
from pilot import BUDGET, CASES, MODELS, RUN


def verify_rows(rows, cases):
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("Predictions fall outside the frozen case ordering")
    for row,case in zip(rows,cases,strict=True):
        sum_tokens = row["first"]["tokens"] + (row["followup"]["tokens"] if row["followup"] else 0)
        if row["tokens"] != sum_tokens or not 0 <= sum_tokens <= BUDGET:
            raise ValueError("Recorded generation goes past 2,048 tokens")
        if row["correct"] != (row["answer"] is not None and Fraction(row["answer"]) == Fraction(case["solution"]["answer"])):
            raise ValueError("Recorded answer and exact math grading disagree")
    return {"median_generated_tokens":median(r["tokens"] for r in rows),
            "max_actual_generated_tokens":max(r["tokens"] for r in rows)}


def audit_model(model, cases, directory=RUN):
    direct_file = read(directory/f"{model}.direct.json")
    tools_file = read(directory/f"{model}.calculation.json")
    for receipt in (direct_file,tools_file):
        if receipt["inputs"]["max_generated_tokens"] != BUDGET or receipt["inputs"]["cases_sha256"] != sha(directory/"cases.json"):
            raise ValueError("Evaluation used a different cohort or generated-token allowance")
    conditions = {**direct_file["scores"],**tools_file["scores"]}
    budgets = {arm:verify_rows(rows,cases) for arm,rows in conditions.items()}
    exact, withheld = conditions["exact"],conditions["withheld"]
    if any(a["first"]!=b["first"] or a["action"]!=b["action"] for a,b in zip(exact,withheld,strict=True)):
        raise ValueError("The tool-result effect must use identical initial requests")
    delivered = [i for i,r in enumerate(exact) if r["action"]["status"]=="executed" and r["followup"] is not None]
    delivered_ids = set(delivered)
    neutral = [withheld[i] if i in delivered_ids else row for i,row in enumerate(exact)]
    raw_neutral_flips = sum(a["correct"] != b["correct"] for i,(a,b) in enumerate(zip(exact,withheld,strict=True))
                            if i not in delivered_ids)
    correct_setup_calls = sum(r["setup_correct"] for r in exact if r["action"]["status"]=="executed")
    return {"generated_tokens":budgets,
            "tool_result_delivered":len(delivered),
            "tool_result_correct":sum(exact[i]["executed_answer_correct"] for i in delivered),
            "model_final_correct_with_tool":sum(exact[i]["correct"] for i in delivered),
            "model_final_correct_with_result_withheld":sum(withheld[i]["correct"] for i in delivered),
            "valid_calls_with_correct_setup":correct_setup_calls,
            "exact_minus_withheld_on_delivered_calls":paired([exact[i] for i in delivered],[withheld[i] for i in delivered]) if delivered else None,
            "exact_minus_withheld_all_neutralized":paired(exact,neutral),
            "no_result_raw_disagreements":raw_neutral_flips}


if __name__ == "__main__":
    cases = read(CASES)
    stats = {model:audit_model(model,cases) for model in MODELS}
    save(RUN/"audit.json",{"cases_sha256":sha(CASES),"max_generated_tokens":BUDGET,"models":stats})
