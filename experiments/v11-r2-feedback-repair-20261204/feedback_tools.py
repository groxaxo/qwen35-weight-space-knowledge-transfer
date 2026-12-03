"""Visible-test feedback helpers for the V11 repair rerun.

Generated Python executes only through the caller-supplied existing Sandbox.
Prompt construction never reads reference implementations or hidden receipts.
"""
from __future__ import annotations

import re
from typing import Callable


def split_tests(row: dict, visible_count: int = 3) -> dict:
    tests = row["tests"]
    if not isinstance(tests, list) or any(not isinstance(x, str) for x in tests):
        raise TypeError("tests must be a list of Python source strings")
    if not 0 < visible_count < len(tests):
        raise ValueError("Need a nonempty visible subset and a nonempty hidden subset")
    return {
        "visible": list(tests[:visible_count]),
        "hidden": list(tests[visible_count:]),
        "visible_indices": list(range(visible_count)),
        "hidden_indices": list(range(visible_count, len(tests))),
    }


def fence(text: str) -> str:
    longest = max((len(x) for x in re.findall(re.escape(chr(96)) + "+", text)), default=0)
    marker = chr(96) * max(3, longest + 1)
    return marker + "python\n" + text + "\n" + marker


def initial_prompt(row: dict) -> str:
    parts = split_tests(row)
    return (
        "Implement the following Python function. Return a concise complete Python "
        "implementation inside one Python code block, without docstrings, comments, "
        "explanations or test code. Preserve the function signature and handle all "
        "specified edge cases. No files, network access, or subprocesses.\n\n"
        + row["spec"]
        + "\n\nRequired interface:\n"
        + row["signature"]
        + "\n\nVisible tests:\n"
        + "\n\n".join(x.strip() for x in parts["visible"])
    )


def regeneration_prompt(row: dict, feedback: str | None = None) -> str:
    preface = "Write a fresh implementation from the specification and visible test evidence."
    if feedback is not None:
        preface += "\nA prior implementation failed. Its observed visible test feedback is:\n" + feedback
    return preface + "\n\n" + initial_prompt(row)


def repair_prompt(row: dict, candidate: str | None, feedback: str | None = None) -> str:
    if candidate is None:
        return regeneration_prompt(row, feedback)
    if feedback is None:
        preface = "Review and repair the proposed implementation against the specification and visible tests."
    else:
        preface = (
            "The proposed implementation FAILED the visible checks. Fix the defects "
            "identified by this actual execution feedback:\n" + feedback
        )
    return (
        preface
        + "\n\n"
        + initial_prompt(row)
        + "\n\nProposed implementation:\n"
        + fence(candidate)
        + "\n\nReturn the corrected complete function now. Use one Python code block "
        "with concise code, no docstrings, comments, explanations or tests."
    )



def _resource_failure(receipt: dict) -> str | None:
    if receipt.get("resource_failure") == "memory":
        state = receipt.get("container_state") or {}
        if state.get("available") is True and state.get("OOMKilled") is True:
            return "memory"
    if receipt.get("resource_failure") == "timeout" or receipt.get("error") == "Execution timeout":
        return "timeout"
    return None


def assess_candidate(
    row: dict,
    raw: str,
    box,
    checker: Callable[[str, str], str],
    include_hidden: bool = False,
) -> dict:
    """Parse/policy check, then grade fixed subsets in the existing sandbox.

    A parser/policy rejection remains a repairable candidate. Infrastructure
    failures are excluded from the repair cohort. Full pass score is None until
    hidden tests are explicitly requested.
    """
    parts = split_tests(row)
    result = {
        "id": row["id"],
        "raw": raw,
        "code": None,
        "visible_passed": False,
        "hidden_passed": None,
        "passed": None,
        "visible_receipt": None,
        "hidden_receipt": None,
        "error": None,
        "error_stage": None,
        "hidden_error": None,
        "hidden_error_stage": None,
        "infrastructure_failure": False,
        "resource_failure": None,
        "hidden_resource_failure": None,
        "eligible_for_repair": False,
        "fully_graded": bool(include_hidden),
    }
    try:
        code = checker(raw, row["signature"])
        if not isinstance(code, str):
            raise TypeError("checker must return source text")
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)[:800]
        result.update(
            error=error,
            error_stage="parse_or_policy",
            visible_receipt={"passed": False, "error": error, "results": []},
            eligible_for_repair=True,
        )
        if include_hidden:
            result.update(hidden_passed=False, passed=False)
        return result

    result["code"] = code
    visible = box.validate({"solution.py": code}, parts["visible"])
    result["visible_receipt"] = visible
    outcomes = visible.get("results", [])
    valid_receipt = (
        not visible.get("error") and len(outcomes) == len(parts["visible"])
        and all(isinstance(x, dict) and isinstance(x.get("passed"), bool) for x in outcomes)
    )
    result["visible_passed"] = bool(valid_receipt and all(x["passed"] for x in outcomes))
    resource = _resource_failure(visible)
    result["resource_failure"] = resource
    result["eligible_for_repair"] = bool(
        (valid_receipt and not result["visible_passed"]) or resource
    )
    if not valid_receipt:
        result["error"] = visible.get("error", "Missing or malformed visible execution receipt")
        result["error_stage"] = (
            "execution_timeout" if resource == "timeout" else
            "execution_memory_limit" if resource == "memory" else "infrastructure"
        )
        result["infrastructure_failure"] = resource is None

    if include_hidden:
        hidden = box.validate({"solution.py": code}, parts["hidden"])
        result["hidden_receipt"] = hidden
        hidden_outcomes = hidden.get("results", [])
        valid_hidden = (
            not hidden.get("error") and len(hidden_outcomes) == len(parts["hidden"])
            and all(isinstance(x, dict) and isinstance(x.get("passed"), bool) for x in hidden_outcomes)
        )
        result["hidden_passed"] = bool(valid_hidden and all(x["passed"] for x in hidden_outcomes))
        if not valid_hidden:
            hidden_resource = _resource_failure(hidden)
            result["hidden_resource_failure"] = hidden_resource
            result["hidden_error"] = hidden.get("error", "Missing or malformed hidden execution receipt")
            result["hidden_error_stage"] = (
                "execution_timeout" if hidden_resource == "timeout" else
                "execution_memory_limit" if hidden_resource == "memory" else "infrastructure"
            )
            result["infrastructure_failure"] = bool(
                result["infrastructure_failure"] or hidden_resource is None
            )
        result["passed"] = bool(result["visible_passed"] and result["hidden_passed"])
    return result


def render_feedback(row: dict, assessment: dict) -> str:
    """Render only predeclared visible tests and visible execution errors."""
    tests = split_tests(row)["visible"]
    receipt = assessment.get("visible_receipt") or {}
    if assessment.get("error_stage") == "parse_or_policy":
        return "The candidate failed parsing or the code policy and could not run.\n" + str(
            receipt.get("error", assessment.get("error", "Unknown parsing error"))
        )
    if receipt.get("error"):
        return "Visible test execution: " + str(receipt["error"])
    results = receipt.get("results", [])
    if len(results) != len(tests):
        raise ValueError("Visible receipt does not match the predeclared visible tests")
    chunks = []
    for i, (test, outcome) in enumerate(zip(tests, results), start=1):
        status = "PASS" if outcome.get("passed") is True else "FAIL"
        chunk = "Visible test " + str(i) + ": " + status + "\n" + test.strip()
        if status == "FAIL":
            chunk += "\nObserved error: " + str(outcome.get("error", "Test failed without an error message"))
        chunks.append(chunk)
    return "\n\n".join(chunks)
