#!/usr/bin/env python3
"""Independent CPU-only bookkeeping audit of the frozen final experiment.

This script does not import the evaluator, run a model, change any score, or
select a checkpoint. It refuses to open sealed data unless the final test and
fresh export replay are already complete. Re-running the registered scorer is
a reproducibility check, not an independent semantic judgment. The emitted
manual-review queue includes every newly correct answer and every flagged
answer from the selected/base arms.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile


GROUPS = ("edit", "locality", "same_subject_control")
STATIC_FIELDS = ("case_id", "group", "fact_id", "subject", "variant_id",
                 "relation", "control_kind", "answers", "competitors",
                 "prompt_sha256", "prompt")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def write_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


def exact_paired(recovered, regressed):
    """Exact McNemar/binomial sign probabilities on discordant pairs only."""
    n = recovered + regressed
    if n == 0:
        two_sided = one_sided = 1.0
    else:
        denominator = 2 ** n
        two_sided = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(recovered, regressed) + 1)) / denominator)
        one_sided = sum(math.comb(n, k) for k in range(recovered, n + 1)) / denominator
    return {"improved": recovered, "worsened": regressed, "discordant": n,
            "exact_two_sided_p": two_sided, "exact_one_sided_improvement_p": one_sided}


def summarize(rows, baseline=None):
    old = {} if baseline is None else {row["case_id"]: row for row in baseline}
    report = {}
    for group in GROUPS:
        items = [row for row in rows if row["group"] == group]
        recovered, regressed, changed = [], [], []
        for row in items:
            if baseline is None:
                continue
            before = old[row["case_id"]]
            if row["correct"] and not before["correct"]:
                recovered.append(row["case_id"])
            if before["correct"] and not row["correct"]:
                regressed.append(row["case_id"])
            if before["prediction"] != row["prediction"]:
                changed.append(row["case_id"])
        report[group] = {"total": len(items), "correct": sum(bool(row["correct"]) for row in items),
                         "recovered": len(recovered), "regressed": len(regressed),
                         "output_changed": len(changed), "recovered_case_ids": recovered,
                         "regressed_case_ids": regressed, "changed_case_ids": changed}
    return report


def expected_test_cases(root, selected_ids):
    """Build label/prompt identity independently after test/replay completion."""
    alias_registry = read_json(root / "data/evaluation_aliases.json")
    require(alias_registry["established_before_validation"] is True, "Aliases were not registered before validation")
    aliases, competitors = alias_registry["aliases"], alias_registry.get("competitors", {})
    all_edits = {row["id"]: row for row in jsonl(root / "data/sealed/edit_test.jsonl")}
    edits = [all_edits[ident] for ident in selected_ids]
    require(all(len(row["variants"]) == 3 for row in edits), "Expected three held-out edit phrasings")
    locality = jsonl(root / "data/sealed/locality_test.jsonl")
    controls = [row for row in jsonl(root / "data/same_subject_controls.jsonl")
                if row.get("edit_fact_id") in selected_ids]
    require(len(controls) == len(selected_ids), "Expected one reused control per selected fact")
    cases = []
    for group, records in (("edit", edits), ("locality", locality), ("same_subject_control", controls)):
        for record in records:
            for variant in record["variants"]:
                item = variant["completion"]; prompt = item["prompt"]
                start, end = item["subject_span"]
                require(prompt[start:end] == record["subject"], "Incorrect subject span")
                require("reference fact:" not in prompt.casefold(), "Reference fact leaked into the final prompt")
                answers = list(dict.fromkeys([*item["answers"], *aliases.get(record["id"], [])]))
                excluded = list(dict.fromkeys([*item.get("competitors", []), *competitors.get(record["id"], [])]))
                cases.append({"case_id": f"{group}/{record['id']}/{variant['id']}",
                              "group": group, "fact_id": record["id"], "subject": record["subject"],
                              "variant_id": variant["id"], "relation": record.get("relation"),
                              "control_kind": record.get("control_kind"), "answers": answers,
                              "competitors": excluded, "prompt": prompt,
                              "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    return cases


def audit_preservation(preservation, root):
    require(preservation is not None, "Missing registered language preservation probe")
    expected_dataset = digest(root / "data/sealed/generic_test.jsonl")
    for arm in ("base", "selected"):
        value = preservation[arm]
        require(value["dataset_sha256"] == expected_dataset, "Generic dataset identity mismatch")
        rows = value["rows"]
        require(len(rows) == 32 == value["paragraphs"], "Generic paragraph count mismatch")
        require(len({row["id"] for row in rows}) == len(rows), "Duplicate generic paragraphs")
        tokens = sum(row["tokens"] for row in rows)
        require(tokens == value["tokens"] and tokens > 0, "Generic token count mismatch")
        mean = sum(row["tokens"] * row["nll"] for row in rows) / tokens
        require(math.isclose(mean, value["mean_nll"], rel_tol=1e-12), "Weighted mean NLL mismatch")
        require(math.isclose(math.exp(mean), value["perplexity"], rel_tol=1e-12), "Perplexity mismatch")
    require([(r["id"], r["tokens"]) for r in preservation["base"]["rows"]]
            == [(r["id"], r["tokens"]) for r in preservation["selected"]["rows"]],
            "Generic arms did not use identical paragraphs and token counts")
    ratio = preservation["selected"]["perplexity"] / preservation["base"]["perplexity"]
    policy = read_json(root / "preservation_protocol.json")
    maximum = 1 + policy["maximum_relative_test_perplexity_increase_for_promotion"]
    require(math.isclose(ratio, preservation["perplexity_ratio"], rel_tol=1e-12), "Perplexity ratio mismatch")
    require(preservation["passes_preservation_gate"] == (ratio <= maximum), "Preservation gate mismatch")
    return {"base_perplexity": preservation["base"]["perplexity"],
            "selected_perplexity": preservation["selected"]["perplexity"],
            "ratio": ratio, "maximum_ratio": maximum, "passes": ratio <= maximum,
            "paragraphs": 32, "tokens_per_arm": preservation["base"]["tokens"]}


def audit(root):
    # No sealed dataset is opened until all three completion receipts are checked.
    started = read_json(root / "runs/test_started.json")
    result = read_json(root / "runs/test_results.json")
    replay = read_json(root / "runs/export_replay.json")
    require(result.get("complete") and replay.get("complete"), "Final test and export replay must finish first")
    selection = read_json(root / "runs/selection.json")
    selection_sha = digest(root / "runs/selection.json")
    require(selection.get("complete") and selection.get("selection_eligible"), "No eligible frozen selection")
    require(read_json(root / "runs/selection_hash.json")["selection_sha256"] == selection_sha, "Selection changed")
    for obj in (started, result, replay):
        require(obj["selection_sha256"] == selection_sha, "Receipts refer to different selections")
    require(replay["test_results_sha256"] == digest(root / "runs/test_results.json"), "Replay tested a different report")
    require(result["test_started_sha256"] == digest(root / "runs/test_started.json"), "Test-start receipt changed")
    require(selection["validation_results_sha256"] == digest(root / "runs/validation_results.json"), "Validation report changed")
    contract = selection["contract"]
    require(result["contract"] == contract, "Final test contract differs from selection")
    require(started["contract_sha256"] == canonical_hash(contract), "Test-start contract differs")
    for group in ("source_sha256", "data_sha256", "sealed_expected_sha256"):
        for name, expected in contract[group].items():
            require(digest(root / name) == expected, f"Frozen input changed: {name}")
    scorer_path = root / "scoring.py"
    module_spec = importlib.util.spec_from_file_location("registered_frozen_scorer", scorer_path)
    scorer = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(scorer)

    selected_ids = selection["selected_edit_ids"]
    require(len(selected_ids) == len(set(selected_ids)), "Duplicate selected facts")
    cases = expected_test_cases(root, selected_ids)
    order = [case["case_id"] for case in cases]
    require(len(order) == len(set(order)), "Duplicate independently constructed case IDs")
    require(order == result["case_order"], "Final case order differs from sealed data")
    require(len(order) == result["case_count"], "Final case count differs")
    counts = dict(Counter(case["group"] for case in cases))
    require(counts["edit"] == len(selected_ids) * 3, "Edited fact count mismatch")
    require(counts["locality"] == 128 and counts["same_subject_control"] == len(selected_ids), "Control count mismatch")
    baseline = result["arms"]["base"]["predictions"]
    base_index = {row["case_id"]: row for row in baseline}
    metrics = {}; review = []
    for name, arm in result["arms"].items():
        rows = arm["predictions"]
        require([row["case_id"] for row in rows] == order, f"Arm case order mismatch: {name}")
        for case, row in zip(cases, rows):
            require(all(case[field] == row[field] for field in STATIC_FIELDS), f"Prompt/label metadata mismatch: {name}/{case['case_id']}")
            detail = scorer.score_answer(row["prediction"], case["answers"], case["competitors"])
            require(detail == row["score_detail"] and detail["correct"] == row["correct"], f"Registered score mismatch: {name}/{case['case_id']}")
            generation = row["generation"]
            require(generation["supported"] is False, "Supported generation in final test")
            require(generation["prompt_sha256"] == case["prompt_sha256"], "Generated prompt differs from final prompt")
            require("states" not in generation and "intervention" not in generation, "Unexpected intervention evidence")
            if name in ("base", "selected"):
                newly_correct = bool(name == "selected" and row["correct"] and not base_index[row["case_id"]]["correct"])
                if newly_correct or detail["needs_review"]:
                    review.append({"arm": name, "case_id": case["case_id"], "group": case["group"],
                                   "fact_id": case["fact_id"], "subject": case["subject"],
                                   "prompt": case["prompt"], "prediction": row["prediction"],
                                   "base_prediction": base_index[row["case_id"]]["prediction"],
                                   "answers": case["answers"], "competitors": case["competitors"],
                                   "registered_correct": row["correct"], "newly_correct": newly_correct,
                                   "registered_score_detail": detail})
        metrics[name] = summarize(rows, None if name == "base" else baseline)
        require(metrics[name] == arm["metrics"] == result["metrics"][name], f"Aggregate metrics mismatch: {name}")
        expected_hashes = selection["base_weight_sha256"] if name == "base" else selection["arms"][name]["actual_weight_sha256"]
        require(arm["actual_weight_sha256"] == expected_hashes, f"Actual weight identity mismatch: {name}")
        if name != "base":
            require(arm["candidate"] == selection["arms"][name]["candidate"], f"Candidate spec differs: {name}")
        duplicate = arm.get("identical_weights_to")
        if duplicate is not None:
            require(arm["actual_weight_sha256"] == result["arms"][duplicate]["actual_weight_sha256"], "Deduplication claimed for different weights")
            require(rows == result["arms"][duplicate]["predictions"], "Identical-weight arm rows differ")

    fact_rows = []
    grouped = {name: defaultdict(list) for name in result["arms"]}
    for name, arm in result["arms"].items():
        for row in arm["predictions"]:
            if row["group"] == "edit":
                grouped[name][row["fact_id"]].append(row)
    for identifier in selected_ids:
        before = grouped["base"][identifier]
        require(len(before) == 3, "Expected exactly three final phrasings per fact")
        entry = {"fact_id": identifier, "subject": before[0]["subject"], "total": 3,
                 "correct_by_arm": {name: sum(bool(row["correct"]) for row in pool[identifier])
                                    for name, pool in grouped.items()}}
        entry["gain"] = entry["correct_by_arm"]["selected"] - entry["correct_by_arm"]["base"]
        fact_rows.append(entry)
    sign = exact_paired(sum(row["gain"] > 0 for row in fact_rows), sum(row["gain"] < 0 for row in fact_rows))
    robust_base = [row["correct_by_arm"]["base"] == 3 for row in fact_rows]
    robust_selected = [row["correct_by_arm"]["selected"] == 3 for row in fact_rows]
    robust = exact_paired(sum(after and not before for before, after in zip(robust_base, robust_selected)),
                          sum(before and not after for before, after in zip(robust_base, robust_selected)))
    robust.update(base_all_three_correct=sum(robust_base), selected_all_three_correct=sum(robust_selected))
    prompt_pair = exact_paired(metrics["selected"]["edit"]["recovered"], metrics["selected"]["edit"]["regressed"])

    require([row["case_id"] for row in replay["rows"]] == order, "Replay case identity mismatch")
    selected_index = {row["case_id"]: row for row in result["arms"]["selected"]["predictions"]}
    replay_exact = 0
    for row in replay["rows"]:
        expected = selected_index[row["case_id"]]
        detail = scorer.score_answer(row["prediction"], expected["answers"], expected["competitors"])
        same = row["prediction"] == expected["prediction"] and detail == expected["score_detail"]
        require(row["expected_prediction"] == expected["prediction"], "Replay expected text differs")
        require(row["identical"] == same and row["correct"] == detail["correct"], "Replay match flag differs")
        replay_exact += int(same)
    require(replay_exact == replay["matches"], "Replay total mismatch")
    require(replay["all_predictions_identical"] == (replay_exact == len(cases)), "Replay all-identical flag mismatch")
    require(replay["loaded_actual_weight_sha256"] == selection["arms"]["selected"]["actual_weight_sha256"], "Replayed checkpoint matrix hashes differ")
    exported = read_json(root / "runs/export.json")
    require(exported["complete"] and exported["selection_sha256"] == selection_sha, "Export does not match selection")
    require(replay["export_sha256"] == digest(root / "runs/export.json"), "Replay export identity differs")
    for name, info in exported["files"].items():
        require(digest(Path(exported["path"]) / name) == info["sha256"], f"Export file changed: {name}")
    preservation = audit_preservation(result["preservation"], root)
    checks = {
        "edit_strictly_above_base": metrics["selected"]["edit"]["correct"] > metrics["base"]["edit"]["correct"],
        "unrelated_no_net_loss": metrics["selected"]["locality"]["correct"] >= metrics["base"]["locality"]["correct"],
        "reused_controls_no_individual_regressions": metrics["selected"]["same_subject_control"]["regressed"] == 0,
        "selected_above_shuffled": metrics["selected"]["edit"]["correct"] > metrics["shuffled"]["edit"]["correct"],
        "generic_perplexity_within_registered_limit": preservation["passes"],
    }
    require(checks == result["promotion_checks"], "Registered promotion checks differ")
    require(all(checks.values()) == result["behavioral_gate_passed"], "Behavioral gate mismatch")
    promotion = read_json(root / "runs/promotion.json")
    expected_promotion = all(checks.values()) and replay_exact == len(cases)
    require(promotion["promote_for_this_registered_factual_scope"] == expected_promotion, "Promotion receipt mismatch")
    require(promotion["export_replay_sha256"] == digest(root / "runs/export_replay.json"), "Promotion replay identity mismatch")
    oracle = read_json(root / "runs/oracle_results.json")
    source_evidence = {
        "selected_mode": selection["selected"]["mode"],
        "plato_eligible_fact_pair_count": oracle["plato_eligible_fact_pair_count"],
        "plato_contributes_to_selected_configs": oracle["plato_contributes_to_selected_configs"],
        "teacher_role": "Eligibility screening: teacher answers both eligibility phrasings correctly under the registered scorer.",
        "native_value_source": "Student supported-minus-bare activations. Support text is externally verified reference-fact text, not a teacher-generated explanation.",
        "interpretation": "If the selected mode is native, this demonstrates writing selected teacher-known/source-verified facts into student weights. It does not demonstrate direct transfer of teacher hidden representations or output-based teacher distillation.",
    }
    inputs = ["runs/selection.json", "runs/validation_results.json", "runs/test_started.json",
              "runs/test_results.json", "runs/export.json", "runs/export_replay.json", "runs/promotion.json",
              "runs/oracle_results.json", "runs/fact_audit.json", "data/evaluation_aliases.json", "scoring.py"]
    return {
        "schema_version": 1, "complete": True, "checks_passed": True,
        "audit_kind": "Independent CPU bookkeeping and frozen-scorer replay; no model execution or label changes.",
        "selected_candidate_id": selection["selected_candidate_id"],
        "selected_fact_count": len(selected_ids), "case_count": len(cases), "case_counts": counts,
        "metrics": metrics, "fact_results": fact_rows,
        "improved_fact_ids": [row["fact_id"] for row in fact_rows if row["gain"] > 0],
        "worsened_fact_ids": [row["fact_id"] for row in fact_rows if row["gain"] < 0],
        "unchanged_fact_ids": [row["fact_id"] for row in fact_rows if row["gain"] == 0],
        "full_recoveries_from_zero_to_three": [row["fact_id"] for row in fact_rows
                                               if row["correct_by_arm"]["base"] == 0 and row["correct_by_arm"]["selected"] == 3],
        "exploratory_statistics": {
            "fact_correct_count_sign_test": sign,
            "all_three_correct_fact_level_mcnemar": robust,
            "prompt_level_naive_mcnemar_descriptive_only": prompt_pair,
            "interpretation": "Phrasings of the same fact are correlated. The prompt-level probability is not an independent-sample significance claim. Fact-level summaries are exploratory, conditional on this deliberately selected small cohort; neither estimates whole-model knowledge retention or general task accuracy.",
        },
        "preservation": preservation, "promotion_checks": checks,
        "registered_scope_gate_passed": expected_promotion,
        "replay": {"matches": replay_exact, "total": len(cases), "all_identical": replay_exact == len(cases),
                   "interpretation": "Serialization reproducibility on the same test, not a second independent test."},
        "source_evidence": source_evidence,
        "manual_review_queue": review,
        "manual_review_status": "Pending human/independent semantic review; this audit deliberately preserves all registered scores.",
        "limitations": [
            "The 18 facts were selected for teacher-correct/student-wrong eligibility and student supported correctness; they are not a random knowledge sample.",
            "Three withheld phrasings per selected fact test recall generalization within those facts, not unseen fact transfer.",
            "Same-subject controls were used during development, and many test spelling rather than a second factual relation.",
            "A no-net-loss unrelated gate can conceal individual regressions; recovered and regressed case IDs are retained separately.",
            "The small 32-paragraph language loss probe does not establish broad preservation of reasoning, coding, multilingual, or multimodal abilities.",
            "Alias scoring is conservative but is not a semantic oracle; review the included newly correct and flagged answers.",
        ],
        "input_sha256": {name: digest(root / name) for name in inputs},
        "audit_source_sha256": digest(Path(__file__).resolve()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    report = audit(root)
    output = args.output or root / "runs/independent_audit.json"
    write_report(output, report)
    print(json.dumps({"audit": str(output), "checks_passed": True,
                      "selected_candidate_id": report["selected_candidate_id"],
                      "selected_facts": report["selected_fact_count"], "case_counts": report["case_counts"],
                      "edit_correct": {name: value["edit"]["correct"] for name, value in report["metrics"].items()},
                      "replay": report["replay"], "registered_scope_gate_passed": report["registered_scope_gate_passed"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
