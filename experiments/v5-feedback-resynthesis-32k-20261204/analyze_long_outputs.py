#!/usr/bin/env python3
"""Describe completed 32k cap outputs without running candidate programs."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from compare_budgets import load_run, extracted_source, sha_file

HERE = Path(__file__).resolve().parent

def tree_hash(code):
    if code is None:
        return None
    normalized = ast.dump(ast.parse(code), include_attributes=False)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def analyze(baseline, candidate):
    cases = []
    for key, current in sorted(candidate["physical"].items()):
        if current["stop_reason"] != "token_cap":
            continue
        previous = baseline["physical"].get(key)
        lines = [line.strip() for line in current["raw"].splitlines() if line.strip()]
        counts = Counter(lines)
        old_tree = tree_hash(previous["code"]) if previous else None
        new_tree = tree_hash(current["code"])
        selected = []
        for arm in candidate["aliases"][key]:
            row = next(row for row in candidate["arms"][arm] if row["id"] == current["id"])
            chosen = row["selected"]
            if chosen["attempt"] == current["attempt"] and chosen["raw_sha256"] == current["raw_sha256"]:
                selected.append({"arm": arm, "public_passed": row["public_passed"], "full_passed": row["full_passed"]})
        cases.append({
            "physical_key": key, "arm": current["arm"], "id": current["id"],
            "attempt": current["attempt"], "output_tokens": current["output_tokens"],
            "raw_sha256": current["raw_sha256"], "raw_characters": len(current["raw"]),
            "extracted_source_characters": len(extracted_source(current["raw"])),
            "nonempty_lines": len(lines), "unique_stripped_lines": len(counts),
            "most_common_stripped_lines": [{"line": line[:180], "occurrences": count,
                                           "display_truncated": len(line) > 180}
                                          for line, count in counts.most_common(8)],
            "code_valid": current["code"] is not None,
            "parse_error": current["receipt"].get("parse_error"),
            "public_passed": current["receipt"]["passed"],
            "public_pass_count": current["receipt"]["pass_count"],
            "selected_in_arms": selected,
            "baseline_output_tokens": previous["output_tokens"] if previous else None,
            "baseline_stop_reason": previous["stop_reason"] if previous else None,
            "baseline_raw_is_prefix": current["raw"].startswith(previous["raw"]) if previous else None,
            "python_ast_sha256_512": old_tree, "python_ast_sha256_32k": new_tree,
            "same_python_ast_as_512": old_tree == new_tree if old_tree is not None and new_tree is not None else None,
        })
    return {
        "complete": True, "scope": "Post-run descriptive CPU analysis; no model or candidate execution",
        "method": {
            "line_counts": "Strip each raw-output line, discard empty lines, count exact remaining strings.",
            "ast_equality": "Compare SHA-256 of ast.dump(ast.parse(accepted_code), include_attributes=False).",
            "interpretation": "Repeated-line counts are descriptive, not a validated detector or neural-circuit diagnosis. Equal ASTs establish unchanged parsed executable structure, not a general semantic-equivalence test.",
        },
        "script_sha256": sha_file(Path(__file__)),
        "validator_sha256": sha_file(HERE / "compare_budgets.py"),
        "baseline_final_report_sha256": baseline["input_sha256"]["runs/FINAL_REPORT.json"],
        "candidate_final_report_sha256": candidate["input_sha256"]["runs/FINAL_REPORT.json"],
        "summary": {
            "physical_candidates": len(candidate["physical"]),
            "candidates_over_512_tokens": sum(row["output_tokens"] > 512 for row in candidate["physical"].values()),
            "token_cap_candidates": len(cases),
            "cap_candidates_with_invalid_code": sum(not row["code_valid"] for row in cases),
            "cap_candidates_with_valid_code": sum(row["code_valid"] for row in cases),
            "cap_candidates_with_same_ast_as_512": sum(row["same_python_ast_as_512"] is True for row in cases),
            "cap_candidates_passing_public": sum(row["public_passed"] for row in cases),
            "selected_full_successes_from_cap_candidates": sum(item["full_passed"] for row in cases for item in row["selected_in_arms"]),
            "max_extracted_source_characters": max((row["extracted_source_characters"] for row in cases), default=0),
        },
        "cases": cases,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=HERE.parent / "qwen35-feedback-resynthesis-pilot-20261204")
    parser.add_argument("--candidate", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    baseline = load_run(args.baseline, 512)
    candidate = load_run(args.candidate, 32768, require_journals=True)
    report = analyze(baseline, candidate)
    if not args.check_only:
        target = args.output or args.candidate / "runs/LONG_OUTPUT_DIAGNOSTIC.json"
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if target.exists():
            if target.read_text(encoding="utf-8") != payload:
                raise ValueError("Refusing to overwrite a different diagnostic: " + str(target))
        else:
            with target.open("x", encoding="utf-8") as stream:
                stream.write(payload)
    print(json.dumps(report["summary"], indent=2))

if __name__ == "__main__":
    main()
