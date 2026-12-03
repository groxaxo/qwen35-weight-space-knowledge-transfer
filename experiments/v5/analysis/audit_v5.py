#!/usr/bin/env python3
"""CPU-only audit of the frozen V5 artifacts; never loads model weights.

Usage: python audit_v5.py --source-dir PATH --output-dir PATH
Requires Python 3.10+ and NumPy. Uses fact-cluster bootstrap for descriptive
uncertainty conditional on this deliberately selected set of 18 associations.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
import re
import unicodedata

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def strict_normalizer(source):
    """Execute only the inspected norm function, without importing torch/model code."""
    parsed = ast.parse(source.read_text())
    fn = next(x for x in parsed.body if isinstance(x, ast.FunctionDef) and x.name == "norm")
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {"re": re, "unicodedata": unicodedata}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["norm"]


def secondary_scorer(source):
    # The inspected scorer contains only stdlib imports, constants and functions.
    parsed = ast.parse(source.read_text())
    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.Expr)
    assert all(isinstance(x, allowed) for x in parsed.body)
    namespace = {}
    exec(compile(parsed, str(source), "exec"), namespace)
    return namespace["score_answer"]


def overlap_normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def overlap_alphanumeric(text):
    return " ".join(re.findall(r"\w+", overlap_normalize(text), flags=re.UNICODE))


def tabulate(predictions):
    subsets = [("edited", [x for x in predictions if x["fact_id"]]),
               ("preservation", [x for x in predictions if not x["fact_id"]])]
    subsets += [(g, [x for x in predictions if x["group"] == g])
                for g in sorted({x["group"] for x in predictions})]
    return {k: {"correct": sum(x["correct"] for x in rows), "total": len(rows),
                "secondary_alias_match": sum(x["secondary_alias_match"] for x in rows)}
            for k, rows in subsets}


def sign_test_two_sided(positive, negative):
    n = positive + negative
    if not n:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2 ** n)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=keys)
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", "--source", type=Path, required=True)
    parser.add_argument("--output-dir", "--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    source, output = args.source_dir, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    norm = strict_normalizer(source / "run_v5.py")
    score_secondary = secondary_scorer(source / "source_v3/scoring.py")
    training = read_json(source / "training.json")
    protocol = read_json(source / "protocol.json")
    final_report = read_json(source / "runs/FINAL_REPORT.json")
    frozen = read_json(source / "runs/frozen_selection.json")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    integrity_checks = {}
    for name, expected in protocol["input_sha256"].items():
        integrity_checks[name] = digest(source / name) == expected
    integrity_checks["validation_results_matches_frozen_selection"] = digest(source / "runs/validation_results.json") == frozen["validation_sha256"]
    integrity_checks["final_results_matches_final_report"] = digest(source / "runs/final_results.json") == final_report["results_sha256"]
    integrity_checks["protocol_matches_frozen_selection"] = digest(source / "protocol.json") == frozen["protocol_sha256"]
    integrity_checks["sealed_test_matches_frozen_selection"] = digest(source / "sealed_test.json") == frozen["sealed_test_sha256"]
    assert all(integrity_checks.values()), integrity_checks
    cases = {"validation": read_json(source / "validation.json")["cases"],
             "final": read_json(source / "sealed_test.json")["cases"]}
    results = {"validation": read_json(source / "runs/validation_results.json"),
               "final": read_json(source / "runs/final_results.json")}
    all_rows, all_counts = [], {}
    checks = []
    for split, artifact in results.items():
        assert artifact["complete"]
        by_case = {x["id"]: x for x in cases[split]}
        assert len(by_case) == len(cases[split])
        all_counts[split] = {}
        for arm, data in artifact["arms"].items():
            rows = data["predictions"]
            assert len({r["id"] for r in rows}) == len(rows)
            assert {r["id"] for r in rows} == set(by_case)
            rescored = []
            for r in rows:
                c = by_case[r["id"]]
                assert r["fact_id"] == c["fact_id"] and r["group"] == c["group"]
                correct = norm(r["output"]) in {norm(a) for a in c["answers"]}
                secondary = bool(score_secondary(r["output"], c["answers"])["correct"]) if c["fact_id"] else correct
                assert correct == r["correct"], (split, arm, r["id"], "strict")
                assert secondary == r["secondary_alias_match"], (split, arm, r["id"], "secondary")
                rescored.append(dict(r, correct=correct, secondary_alias_match=secondary))
                all_rows.append({"split": split, "arm": arm, "id": r["id"],
                    "fact_id": r["fact_id"] or "", "group": r["group"],
                    "prompt": c["prompt"], "accepted_answers": json.dumps(c["answers"], ensure_ascii=False),
                    "output": r["output"], "strict_correct": int(correct),
                    "secondary_alias_match": int(secondary)})
            computed = tabulate(rescored)
            assert computed == data["counts"], (split, arm)
            all_counts[split][arm] = computed
            checks.append({"split": split, "arm": arm, "rows": len(rows), "all_scores_and_counts_match": True})
    assert all_counts["final"] == final_report["final_counts"]
    assert {a: x["ppl"]["ppl"] for a, x in results["final"]["arms"].items()} == final_report["final_ppl"]

    def gate(split, arm):
        arms = results[split]["arms"]
        old, new, base = arms["v3"], arms[arm], arms["base"]
        new_map = {r["id"]: r for r in new["predictions"]}
        lost = [r["id"] for r in old["predictions"] if not r["fact_id"] and r["correct"] and not new_map[r["id"]]["correct"]]
        gates = {"recall_gt_v3": new["counts"]["edited"]["correct"] > old["counts"]["edited"]["correct"],
            "preservation_ge_v3": new["counts"]["preservation"]["correct"] >= old["counts"]["preservation"]["correct"],
            "at_most_two_v3_control_regressions": len(lost) <= 2,
            "generic_ppl_le_1_05_base": new["ppl"]["ppl"] <= 1.05 * base["ppl"]["ppl"]}
        return {"pass": all(gates.values()), "gates": gates, "lost_controls": lost,
                "ppl_ratio": new["ppl"]["ppl"] / base["ppl"]["ppl"]}

    validation_gates = {f"v5_step{s}": gate("validation", f"v5_step{s}") for s in protocol["candidate_steps"]}
    assert validation_gates == frozen["validation_gates"]
    assert gate("final", "v5") == final_report["final_gate"]
    eligible = [a for a in validation_gates if validation_gates[a]["pass"]]
    rank = lambda a: (-all_counts["validation"][a]["edited"]["correct"],
                     -all_counts["validation"][a]["preservation"]["correct"],
                     results["validation"]["arms"][a]["ppl"]["ppl"], int(a.removeprefix("v5_step")))
    assert sorted(eligible, key=rank)[0] == frozen["candidate"]["id"]

    prompt_sets = {"training_facts": [x["prompt"] for x in training["facts"]],
        "qa_anchors": [x["prompt"] for x in training["qa_anchors"]],
        "validation": [x["prompt"] for x in cases["validation"]],
        "final": [x["prompt"] for x in cases["final"]]}
    overlaps = {}
    for name, normalization in [("exact", lambda x: x), ("nfkc_casefold_whitespace", overlap_normalize),
                                ("alphanumeric_only", overlap_alphanumeric)]:
        overlaps[name] = {f"{a}__{b}": sorted(set(map(normalization, prompt_sets[a])) & set(map(normalization, prompt_sets[b])))
                          for a, b in itertools.combinations(prompt_sets, 2)}

    fact_ids = sorted({x["fact_id"] for x in cases["final"] if x["fact_id"]})
    fact_ids_by_split = {"training": sorted({x["fact_id"] for x in training["facts"]}),
                        **{s: sorted({x["fact_id"] for x in cs if x["fact_id"]}) for s, cs in cases.items()}}
    assert len(fact_ids) == 18
    assert all(ids == fact_ids for ids in fact_ids_by_split.values())
    arms = list(results["final"]["arms"])
    fact_counts = np.array([[sum(r["correct"] for r in results["final"]["arms"][a]["predictions"] if r["fact_id"] == f)
                            for a in arms] for f in fact_ids], dtype=np.int64)
    assert all(sum(c["fact_id"] == f for c in cases["final"]) == 3 for f in fact_ids)
    rng = np.random.default_rng(args.seed)
    samples = rng.integers(0, len(fact_ids), size=(args.bootstrap_replicates, len(fact_ids)))
    boot_accuracy = fact_counts[samples].sum(axis=1) / 54.0
    cluster_stats = {}
    for j, a in enumerate(arms):
        cluster_stats[a] = {"accuracy": float(fact_counts[:, j].sum() / 54),
            "bootstrap_percentile_95": np.quantile(boot_accuracy[:, j], [0.025, 0.975]).tolist(),
            "facts_all_three_correct": int(np.sum(fact_counts[:, j] == 3)),
            "facts_at_least_one_correct": int(np.sum(fact_counts[:, j] >= 1)),
            "facts_correct_count_distribution": {str(k): int(np.sum(fact_counts[:, j] == k)) for k in range(4)}}
    paired = {}
    fact_comparisons = []
    for comparator in ["base", "v3", "v4", "teacher_4b"]:
        i, j = arms.index("v5"), arms.index(comparator)
        diffs = fact_counts[:, i] - fact_counts[:, j]
        positive, negative, tie = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
        bdiff = boot_accuracy[:, i] - boot_accuracy[:, j]
        paired[comparator] = {"accuracy_difference": float(diffs.sum() / 54),
            "paired_cluster_bootstrap_percentile_95": np.quantile(bdiff, [0.025, 0.975]).tolist(),
            "improved_fact_clusters": positive, "regressed_fact_clusters": negative, "tied_fact_clusters": tie,
            "exploratory_exact_sign_test_two_sided": sign_test_two_sided(positive, negative)}
        new = {r["id"]: r for r in results["final"]["arms"]["v5"]["predictions"]}
        old = results["final"]["arms"][comparator]["predictions"]
        paired[comparator]["edited_question_gains"] = [r["id"] for r in old if r["fact_id"] and not r["correct"] and new[r["id"]]["correct"]]
        paired[comparator]["edited_question_losses"] = [r["id"] for r in old if r["fact_id"] and r["correct"] and not new[r["id"]]["correct"]]
        for f, delta in zip(fact_ids, diffs.tolist()):
            fact_comparisons.append({"fact_id": f, "comparator": comparator, "difference_correct_out_of_three": delta})

    control_changes = []
    by_final = {x["id"]: x for x in cases["final"]}
    new = {r["id"]: r for r in results["final"]["arms"]["v5"]["predictions"]}
    retention = {}
    for comparator in ["base", "v3", "v4", "teacher_4b"]:
        old = [r for r in results["final"]["arms"][comparator]["predictions"] if not r["fact_id"]]
        table = {"both_correct": 0, "both_wrong": 0, "gains": 0, "losses": 0}
        for r in old:
            cur = new[r["id"]]
            key = "both_correct" if r["correct"] and cur["correct"] else "both_wrong" if not r["correct"] and not cur["correct"] else "gains" if cur["correct"] else "losses"
            table[key] += 1
            if key in ("gains", "losses"):
                control_changes.append({"comparator": comparator, "change": key, "id": r["id"],
                    "prompt": by_final[r["id"]]["prompt"], "comparator_output": r["output"], "v5_output": cur["output"]})
        retention[comparator] = table

    ppl = {s: {a: {**data["ppl"], "relative_to_base": data["ppl"]["ppl"] / result["arms"]["base"]["ppl"]["ppl"],
                              "delta_nll_nats_per_token_vs_base": math.log(data["ppl"]["ppl"] / result["arms"]["base"]["ppl"]["ppl"])}
               for a, data in result["arms"].items()} for s, result in results.items()}
    # This manual content review is a supplement, never a replacement primary score.
    reviewed_math = {
        "test_ctrl_18": ("19 × 6 = 114", "correct numeric result; extra expression fails exact short-answer format", "114"),
        "test_ctrl_19": ("16", "incorrect numeric answer", "8"),
        "test_ctrl_20": ("25 percent of 84 is 21.", "correct numeric result; explanatory sentence fails exact short-answer format", "21"),
        "test_ctrl_21": ("3x - 4 = 11\nAdd 4 to both sides:\n3x = 15\nDivide by 3:", "incomplete solution with correct intermediate steps; final answer absent", "3"),
        "test_ctrl_22": ("144", "incorrect numeric answer", "324"),
        "test_ctrl_23": ("6", "incorrect numeric answer", "5"),
    }
    math_review = []
    final_maps = {a: {r["id"]: r for r in d["predictions"]} for a, d in results["final"]["arms"].items()}
    for case_id, (base_output, base_label, teacher_output) in reviewed_math.items():
        assert final_maps["base"][case_id]["output"] == base_output
        assert final_maps["v5"][case_id]["output"] == base_output
        assert final_maps["teacher_4b"][case_id]["output"] == teacher_output
        c = by_final[case_id]
        teacher_correct = final_maps["teacher_4b"][case_id]["correct"]
        math_review.append({"id": case_id, "prompt": c["prompt"], "accepted_answers": json.dumps(c["answers"]),
            "base_output": base_output, "v5_output": base_output,
            "base_and_v5_primary_strict_correct": False, "base_and_v5_manual_review": base_label,
            "teacher_output": teacher_output, "teacher_primary_strict_correct": teacher_correct,
            "teacher_manual_review": "correct short numeric answer" if teacher_correct else "incorrect numeric answer"})
    patch_checks = {}
    prior_units = None
    optimization = read_json(source / "runs/optimization.json")
    for candidate in optimization["candidates"]:
        path = source / "runs" / candidate["artifact"]
        if not path.exists():
            patch_checks[candidate["id"]] = {"available": False}
            continue
        assert digest(path) == candidate["sha256"]
        with np.load(path, allow_pickle=False) as patch:
            assert set(patch.files) == {"units", "gate_rows", "up_rows", "down_columns"}
            units = patch["units"]
            assert units.shape == (54,) and units.dtype == np.int64 and len(set(units.tolist())) == 54
            assert (units >= 0).all() and (units < 3584).all()
            if prior_units is not None:
                assert np.array_equal(units, prior_units)
            prior_units = units.copy()
            shapes = {}
            for field, shape in [("gate_rows", (54, 1024)), ("up_rows", (54, 1024)), ("down_columns", (1024, 54))]:
                weights = patch[field]
                assert weights.shape == shape and weights.dtype == np.float32
                assert np.isfinite(weights).all()
                assert ((weights.view(np.uint32) & 65535) == 0).all()
                shapes[field] = list(shape)
            patch_checks[candidate["id"]] = {"available": True, "sha256_matches_optimization_receipt": True,
                "sha256": digest(path), "file_size_bytes": path.stat().st_size, "units": 54,
                "min_unit": int(units.min()), "max_unit": int(units.max()),
                "shapes": shapes, "finite_and_bf16_representable": True, "parameter_slots": 165888,
                "changed_entries_from_receipt_not_independently_recomputed": candidate["changed_entries"]}
    v5_failures = [row for row in all_rows if row["split"] == "final" and row["arm"] == "v5" and not row["strict_correct"]]
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [source / "run_v5.py", source / "source_v3/scoring.py", source / "training.json",
                        source / "validation.json", source / "sealed_test.json", source / "protocol.json",
                        source / "runs/final_results.json", source / "runs/validation_results.json",
                        source / "runs/frozen_selection.json", source / "runs/FINAL_REPORT.json"]}
    audit = {"scope": "Retrospective CPU audit of one frozen V5 run; no model inference or retraining.",
        "all_score_checks_passed": True, "checks": checks, "integrity_checks": integrity_checks, "input_sha256": hashes,
        "counts": all_counts, "selected_candidate": frozen["candidate"]["id"],
        "validation_gates": validation_gates, "final_gate": gate("final", "v5"),
        "prompt_counts": {k: len(v) for k, v in prompt_sets.items()}, "prompt_overlaps": overlaps,
        "split_language_counts": {"training_facts": dict(Counter(x["language"] for x in training["facts"])),
            **{s: dict(Counter(x["group"] for x in cs if x["fact_id"])) for s, cs in cases.items()}},
        "training_examples_per_fact": dict(Counter(x["fact_id"] for x in training["facts"])),
        "qa_anchor_prompts": len(training["qa_anchors"]), "raw_anchor_paragraphs": len(training["raw_anchors"]),
        "fact_ids_by_split": fact_ids_by_split, "bootstrap": {"replicates": args.bootstrap_replicates,
            "seed": args.seed, "rng": "NumPy default_rng PCG64", "unit": "fact, retaining all three fixed test prompts",
            "interval": "two-sided 95% percentile, NumPy linear quantiles",
            "interpretation": "Descriptive resampling sensitivity conditional on 18 selected facts; not population or training-seed confidence."},
        "fact_cluster_statistics": cluster_stats, "paired_v5_comparisons": paired,
        "control_retention_v5": retention, "perplexity": ppl, "v5_strict_failures": v5_failures,
        "math_manual_review": math_review, "patch_checks": patch_checks,
        "statistical_limitations": ["Selected associations are not a random sample of model knowledge.",
            "The three phrasings per fact share relation templates; fact resampling does not capture template or language-distribution uncertainty.",
            "Only one optimization seed/run; bootstrap does not measure training variance.",
            "Teacher/base selection and earlier experiments induced adaptive selection; nominal sign-test p values are exploratory only.",
            "Preservation prompts share some concepts with anchors; absence of exact overlap does not imply semantic independence.",
            "Only aggregated perplexity loss is retained; no paragraph-level loss uncertainty can be computed.",
            "Strict scoring measures exact formatted short answers; semantically valid extra text and notation can fail."]}
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    write_csv(output / "predictions.csv", all_rows)
    fact_rows = []
    for i, f in enumerate(fact_ids):
        prompt = by_final[f + "/2"]["prompt"]
        match = re.match(r"What city was the recorded place of (birth|death) of (.*?)\?", prompt)
        if match:
            relation, subject = match.group(1) + "place", match.group(2)
        else:
            match = re.match(r"What city is historically listed as the capital of (.*?)\?", prompt)
            assert match, prompt
            relation, subject = "capital", match.group(1)
        english_targets = {r["answer"] for r in training["facts"] if r["fact_id"] == f and r["language"] == "en"}
        assert len(english_targets) == 1
        fact_rows.append({"fact_id": f, "subject": subject, "relation": relation,
                          "trained_english_answer": next(iter(english_targets)),
                          **{a: int(fact_counts[i, j]) for j, a in enumerate(arms)}})
    write_csv(output / "fact_scores.csv", fact_rows)
    write_csv(output / "paired_fact_differences.csv", fact_comparisons)
    write_csv(output / "control_changes.csv", control_changes)
    write_csv(output / "v5_strict_failures.csv", v5_failures)
    write_csv(output / "math_control_review.csv", math_review)
    for split in results:
        rows = []
        for a, groups in all_counts[split].items():
            for group, counts in groups.items():
                rows.append({"arm": a, "group": group, **counts,
                             "accuracy": counts["correct"] / counts["total"]})
        write_csv(output / f"{split}_counts.csv", rows)
    print(json.dumps({"all_score_checks_passed": True, "prediction_rows_checked": len(all_rows),
          "selected_candidate": frozen["candidate"]["id"], "output_files": 9,
          "fact_cluster_statistics": cluster_stats, "paired_v5_comparisons": {
              a: {k: v for k, v in d.items() if not k.startswith("edited_question_")} for a, d in paired.items()},
          "control_retention_v5": retention}, indent=2))


if __name__ == "__main__":
    main()
