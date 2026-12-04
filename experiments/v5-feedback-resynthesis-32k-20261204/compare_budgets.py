#!/usr/bin/env python3
"""CPU-only, read-only comparison of completed 512-token and 32k development runs.

No model imports, candidate execution, journal edits, or GPU work. Reports are
written only after both runs and all candidate/frozen-selection artifacts pass
validation. Run --self-test or --validate-baseline without writing any reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BASELINE = HERE.parent / "qwen35-feedback-resynthesis-pilot-20261204"
ARMS = tuple(
    [f"{role}_factorial_{style}_{feedback}"
     for role in ("original", "v5")
     for style in ("fresh", "anchored")
     for feedback in ("none", "feedback")]
    + [f"{role}_workflow_{policy}"
       for role in ("original", "v5") for policy in ("feedback", "restart")]
    + ["teacher_factorial_fresh_feedback"]
)
GEN_FIELDS = (
    "id", "arm", "attempt", "prompt", "seed", "raw", "raw_sha256",
    "input_tokens", "output_tokens", "stop_reason", "generation_batch_seconds",
    "generation_batch_size", "allocated_generation_seconds", "sampled",
    "prompt_sha256",
)
OLD_TOKEN_CAP = 512
OLD_SOURCE_CAP = 12000


class ComparisonError(Exception):
    pass


class IncompleteRun(ComparisonError):
    pass


def require(condition, message):
    if not condition:
        raise ComparisonError(message)


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha_obj(value):
    return sha_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":")))


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def completed(root):
    path = root / "runs" / "FINAL_REPORT.json"
    if not path.is_file():
        raise IncompleteRun(f"Not complete: {path} is absent. No reports written.")
    value = read_json(path)
    if value.get("complete") is not True:
        raise IncompleteRun(f"Not complete: {path}. No reports written.")
    return value


def extracted_source(raw):
    # Match pilot_common.checked exactly; this does not parse or execute code.
    blocks = re.findall(r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}",
                        raw, re.S | re.I)
    return (blocks[0] if blocks else raw).strip() + "\n"


def physical_key(candidate):
    arm = candidate["arm"]
    if candidate.get("shared_initial"):
        require("_workflow_" in arm and candidate["attempt"] == 1,
                "Invalid shared-initial marker")
        arm = arm.split("_workflow_", 1)[0] + "_shared_initial"
    return f"{arm}__{candidate['id']}__a{candidate['attempt']}"


def collect_physical(arms):
    physical, aliases = {}, {}
    for arm in ARMS:
        if arm not in arms:
            continue
        for row in arms[arm]:
            for original in row["attempts"]:
                key = physical_key(original)
                canonical = dict(original)
                canonical.pop("shared_initial", None)
                canonical["arm"] = key.split("__", 1)[0]
                if key in physical:
                    require(sha_obj(physical[key]) == sha_obj(canonical),
                            f"Inconsistent shared generation: {key}")
                else:
                    physical[key] = canonical
                    aliases[key] = []
                aliases[key].append(arm)
    return physical, aliases


def receipt_success(receipt, candidate, suite, expected, label):
    require(isinstance(receipt, dict), f"{label}: missing receipt")
    require(receipt.get("infrastructure") is False,
            f"{label}: unresolved infrastructure")
    require(receipt["task_id"] == candidate["id"] and
            receipt["attempt"] == candidate["attempt"], f"{label}: identity")
    require(receipt["raw_sha256"] == sha_text(candidate["raw"]),
            f"{label}: receipt raw hash")
    code = candidate["code"]
    require(receipt["candidate_sha256"] ==
            sha_text(code if code is not None else candidate["raw"]),
            f"{label}: candidate hash")
    require(receipt["code_valid"] is (code is not None),
            f"{label}: code validity")
    require(receipt["suite_sha256"] == sha_obj(suite) and
            receipt["expected_count"] == expected, f"{label}: test suite")
    checks = receipt["checks"]
    require(len(checks) <= expected, f"{label}: too many checks")
    check_ids = [check["check_id"] for check in checks]
    require(len(set(check_ids)) == len(check_ids) and
            all(1 <= x <= expected for x in check_ids), f"{label}: check IDs")
    require(all(type(check["passed"]) is bool for check in checks),
            f"{label}: nonboolean check")
    passed_count = sum(check["passed"] for check in checks)
    require(receipt["pass_count"] == passed_count,
            f"{label}: pass count disagrees with checks")
    success = (code is not None and receipt["resource"] is None and
               len(checks) == expected and passed_count == expected)
    require(receipt["passed"] is success, f"{label}: pass flag disagrees")
    return success


def selection_key(candidate):
    receipt = candidate["receipt"]
    return (int(receipt["passed"]), receipt["pass_count"],
            int(receipt["resource"] is None), int(receipt["code_valid"]),
            -candidate["attempt"])


def selected_metrics(rows):
    history = [candidate for row in rows for candidate in row["attempts"]]
    return {
        "n": len(rows),
        "passed": sum(row["full_passed"] for row in rows),
        "public_passed": sum(row["public_passed"] for row in rows),
        "hidden_passed": sum(row["hidden_passed"] for row in rows),
        "public_pass_hidden_fail": sum(row["public_passed"] and
                                      not row["hidden_passed"] for row in rows),
        "selected_parse_failure": sum(row["selected"]["code"] is None for row in rows),
        "candidate_resource_failures": sum(x["receipt"]["resource"] is not None
                                           for x in history),
        "attempts": len(history),
        "input_tokens": sum(x["input_tokens"] for x in history),
        "output_tokens": sum(x["output_tokens"] for x in history),
        "first_attempt_public_pass": sum(row["attempts"][0]["receipt"]["passed"]
                                         for row in rows),
        "max_attempts": max(len(row["attempts"]) for row in rows),
    }


def load_run(root, expected_budget, require_journals=False):
    root = root.resolve()
    final = completed(root)
    inputs = {}

    def read(relative):
        path = root / relative
        require(path.is_file(), f"Missing completed-run artifact: {path}")
        inputs[relative] = sha_file(path)
        return read_json(path)

    inputs["runs/FINAL_REPORT.json"] = sha_file(root / "runs/FINAL_REPORT.json")
    protocol = read("protocol.json")
    info = read("runs/run_info.json")
    frozen = read("runs/frozen_public_selection.json")
    require(protocol["generation_budget"] == expected_budget and
            protocol["max_answer_tokens"] == expected_budget and
            protocol["workflow"]["max_new_tokens"] == expected_budget,
            f"{root.name}: inconsistent generation budget")
    require(protocol["workflow"]["total_generation_cap"] ==
            expected_budget * protocol["workflow"]["max_candidates"],
            f"{root.name}: cumulative budget")
    require(info["protocol_sha256"] == inputs["protocol.json"] ==
            frozen["protocol_sha256"], f"{root.name}: protocol binding")
    require(final["public_selection_sha256"] ==
            inputs["runs/frozen_public_selection.json"],
            f"{root.name}: frozen-selection file hash")
    require(frozen["selected_before_withheld_scoring"] is True,
            f"{root.name}: missing selection-freeze declaration")
    require(set(final["arms"]) == set(ARMS) == set(frozen["arms"]),
            f"{root.name}: expected exactly 13 arms")
    require(final["n_families"] == 20, f"{root.name}: expected 20 families")
    require(final["original_checkpoints_unchanged"] is True and
            final["weight_patch_written"] is False and final["promote"] is False,
            f"{root.name}: unexpected checkpoint/promotion status")
    for name, expected_hash in protocol["source_hashes"].items():
        path = root / name
        require(path.is_file() and sha_file(path) == expected_hash,
                f"{root.name}: pinned source changed: {name}")
        inputs[name] = expected_hash
    require(info["runner_sha256"] == sha_file(root / "run_pilot.py"),
            f"{root.name}: runner hash")
    for name, expected_hash in protocol["data_sha256"].items():
        path = root / f"{name}.json"
        require(path.is_file() and sha_file(path) == expected_hash,
                f"{root.name}: pinned data changed: {name}")
        inputs[f"{name}.json"] = expected_hash
    public = {row["id"]: row for row in read("public_contracts.json")}
    hidden = read("withheld_grading.json")
    require(len(public) == 20 and set(public) == set(hidden),
            f"{root.name}: task identities")
    require(frozen["withheld_sha256"] == inputs["withheld_grading.json"],
            f"{root.name}: withheld-suite hash")
    ids = set(public)
    arms, arm_metrics = {}, {}
    for arm in ARMS:
        artifact = read(f"runs/{arm}_final.json")
        require(artifact.get("complete") is True, f"{arm}: incomplete")
        rows = artifact["rows"]
        require(len(rows) == 20 and {row["id"] for row in rows} == ids,
                f"{arm}: missing, extra, or duplicate task")
        frozen_rows = frozen["arms"][arm]
        require(len(frozen_rows) == 20 and
                {row["id"] for row in frozen_rows} == ids, f"{arm}: freeze tasks")
        frozen_by_id = {row["id"]: row for row in frozen_rows}
        normalized = []
        for row in rows:
            task_id = row["id"]
            label = f"{root.name}/{arm}/{task_id}"
            history = row["attempts"]
            workflow = "_workflow_" in arm
            limit = protocol["workflow"]["max_candidates"] if workflow else 1
            require(1 <= len(history) <= limit, f"{label}: attempt count")
            require([x["attempt"] for x in history] ==
                    list(range(1, len(history) + 1)), f"{label}: attempt sequence")
            for candidate in history:
                require(candidate["id"] == task_id and candidate["arm"] == arm,
                        f"{label}: candidate identity")
                require(candidate.get("shared_initial", False) is
                        bool(workflow and candidate["attempt"] == 1),
                        f"{label}: shared-initial marker")
                require(candidate["raw_sha256"] == sha_text(candidate["raw"]) and
                        candidate["prompt_sha256"] == sha_text(candidate["prompt"]),
                        f"{label}: raw/prompt hash")
                n = candidate["output_tokens"]
                require(type(n) is int and 0 < n <= expected_budget,
                        f"{label}: output token count")
                require(0 < candidate["input_tokens"] <=
                        protocol["workflow"]["input_cap"], f"{label}: input cap")
                require(candidate["stop_reason"] in
                        ("eos", "token_cap", "other_stop"), f"{label}: stop reason")
                require(candidate["stop_reason"] != "token_cap" or n == expected_budget,
                        f"{label}: token-cap classification")
                require(candidate["sampled"] is workflow and
                        candidate["generation_batch_size"] == (1 if workflow else 4),
                        f"{label}: sampling/batch policy")
                require(candidate["allocated_generation_seconds"] >= 0 and
                        math.isclose(candidate["allocated_generation_seconds"] *
                                     candidate["generation_batch_size"],
                                     candidate["generation_batch_seconds"],
                                     rel_tol=1e-9, abs_tol=1e-8),
                        f"{label}: generation time allocation")
                code = candidate["code"]
                if code is not None:
                    require(code == extracted_source(candidate["raw"]),
                            f"{label}: code extraction")
                    require(len(code) <= protocol.get("max_source_characters", 12000),
                            f"{label}: source cap")
                receipt_success(candidate["receipt"], candidate,
                                public[task_id]["public"], 3, label + "/public")
            require(sum(x["output_tokens"] for x in history) <=
                    protocol["workflow"]["total_generation_cap"],
                    f"{label}: cumulative output cap")
            if workflow:
                require(not any(x["receipt"]["passed"] for x in history[:-1]),
                        f"{label}: continued after public success")
                require(len(history) == limit or history[-1]["receipt"]["passed"],
                        f"{label}: premature workflow termination")
            selected = row["selected"]
            expected_selection = max(history, key=selection_key)
            require(sha_obj(selected) == sha_obj(expected_selection),
                    f"{label}: selected candidate differs from public policy")
            frozen_record = frozen_by_id[task_id]
            require(frozen_record == {
                "id": task_id, "attempt": selected["attempt"],
                "candidate_sha256": selected["receipt"]["candidate_sha256"],
                "raw_sha256": selected["raw_sha256"],
                "public_receipt_sha256": sha_obj(selected["receipt"]),
            }, f"{label}: selected candidate not bound to freeze")
            public_passed = bool(selected["receipt"]["passed"])
            if selected["code"] is None:
                require(row["receipt"] is None and row.get("reason") == "parse_or_policy",
                        f"{label}: invalid-code withheld skip")
                hidden_passed = False
            else:
                hidden_passed = receipt_success(row["receipt"], selected,
                                                hidden[task_id], 4, label + "/withheld")
            full_passed = public_passed and hidden_passed
            require(row.get("hidden_passed", False) is hidden_passed and
                    row["passed"] is full_passed, f"{label}: full result")
            normalized.append({
                "id": task_id, "selected": selected, "attempts": history,
                "public_passed": public_passed, "hidden_passed": hidden_passed,
                "full_passed": full_passed,
            })
        arms[arm] = sorted(normalized, key=lambda row: row["id"])
        computed = selected_metrics(normalized)
        for key, value in computed.items():
            if key == "hidden_passed":
                continue
            require(final["arms"][arm][key] == value and
                    artifact["metrics"][key] == value,
                    f"{root.name}/{arm}: reported {key} disagrees with artifacts")
        arm_metrics[arm] = computed
    physical, aliases = collect_physical(arms)
    logical = sum(len(row["attempts"]) for rows in arms.values() for row in rows)
    require(logical - len(physical) == 40,
            f"{root.name}: expected exactly 40 reused initial candidates")
    journal_dir = root / "runs/generations"
    if require_journals:
        require(journal_dir.is_dir(), f"{root.name}: generation journal absent")
        observed = {path.stem for path in journal_dir.glob("*.json")}
        require(observed == set(physical),
                f"{root.name}: missing/extra journal keys "
                f"(missing={len(set(physical)-observed)}, extra={len(observed-set(physical))})")
        for key, candidate in physical.items():
            journal = read(f"runs/generations/{key}.json")
            require(set(journal) == set(GEN_FIELDS),
                    f"{root.name}/{key}: journal fields")
            require(journal == {name: candidate[name] for name in GEN_FIELDS},
                    f"{root.name}/{key}: journal differs from final history")
    return {
        "root": str(root), "protocol": protocol, "info": info, "final": final,
        "arms": arms, "arm_metrics": arm_metrics, "physical": physical,
        "aliases": aliases, "logical_candidates": logical, "input_sha256": inputs,
        "journal_validation": ("all physical candidate outputs reconciled"
                               if require_journals else
                               "baseline reconstructed from complete histories; no journal"),
    }


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paired(baseline, candidate, seed, label, resamples):
    require(set(baseline) == set(candidate) and len(baseline) > 0,
            "Paired comparison needs identical nonempty task sets")
    ids = sorted(baseline)
    differences = [int(candidate[key]) - int(baseline[key]) for key in ids]
    wins = [key for key, difference in zip(ids, differences) if difference == 1]
    losses = [key for key, difference in zip(ids, differences) if difference == -1]
    discordant = len(wins) + len(losses)
    p = (min(1.0, 2 * sum(math.comb(discordant, i)
                         for i in range(min(len(wins), len(losses)) + 1)) /
             (2 ** discordant)) if discordant else 1.0)
    derived_seed = int(sha_text(f"{seed}|{label}")[:16], 16)
    rng = random.Random(derived_seed)
    n = len(ids)
    bootstrap = [100 * sum(differences[rng.randrange(n)] for _ in range(n)) / n
                 for _ in range(resamples)]
    return {
        "n": n, "baseline_successes": sum(baseline.values()),
        "candidate_successes": sum(candidate.values()),
        "wins": len(wins), "losses": len(losses), "ties": n - discordant,
        "both_pass": sum(baseline[key] and candidate[key] for key in ids),
        "both_fail": sum(not baseline[key] and not candidate[key] for key in ids),
        "delta_pp": 100 * sum(differences) / n,
        "paired_bootstrap_ci95_pp": [percentile(bootstrap, .025),
                                      percentile(bootstrap, .975)],
        "exact_mcnemar_two_sided_p": p,
        "bootstrap_resamples": resamples, "bootstrap_seed": derived_seed,
        "win_task_ids": wins, "loss_task_ids": losses,
    }


def distribution(values):
    return {
        "n": len(values), "total": sum(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p95": percentile(values, .95),
        "max": max(values) if values else None,
    }


def physical_metrics(run):
    values = list(run["physical"].values())
    over_source = {key: value for key, value in run["physical"].items()
                   if len(extracted_source(value["raw"])) > OLD_SOURCE_CAP}
    generate_calls = sum(1 / value["generation_batch_size"] for value in values)
    require(generate_calls.is_integer(), "Incomplete physical batch accounting")
    return {
        "logical_candidate_uses": run["logical_candidates"],
        "physical_generated_candidates": len(values),
        "shared_initial_uses_removed": run["logical_candidates"] - len(values),
        "model_generate_calls_from_complete_batch_sizes": int(generate_calls),
        "stop_reasons": dict(Counter(value["stop_reason"] for value in values)),
        "over_512_output_tokens": sum(value["output_tokens"] > OLD_TOKEN_CAP for value in values),
        "output_tokens": distribution([value["output_tokens"] for value in values]),
        "input_tokens": distribution([value["input_tokens"] for value in values]),
        "decoded_raw_characters": distribution([len(value["raw"]) for value in values]),
        "extracted_source_characters": distribution(
            [len(extracted_source(value["raw"])) for value in values]),
        "deduplicated_allocated_generation_seconds": sum(
            value["allocated_generation_seconds"] for value in values),
        "runner_wall_seconds": run["final"]["runtime_seconds"],
        "reported_peak_allocated_mib": run["final"]["peak_allocated_mib"],
        "source_cap_compatibility": {
            "old_source_character_limit": OLD_SOURCE_CAP,
            "current_source_character_limit": run["protocol"].get("max_source_characters", 12000),
            "extracted_sources_over_old_limit": len(over_source),
            "over_old_limit_and_code_valid": sum(
                value["receipt"]["code_valid"] for value in over_source.values()),
            "over_old_limit_and_public_pass": sum(
                value["receipt"]["passed"] for value in over_source.values()),
            "physical_keys_over_old_limit": sorted(over_source),
        },
    }


def prefix_relation(baseline, candidate):
    if baseline == candidate:
        return "equal" if baseline else "both_empty"
    if not baseline:
        return "baseline_empty"
    if not candidate:
        return "candidate_empty"
    if candidate.startswith(baseline):
        return "baseline_is_proper_prefix"
    if baseline.startswith(candidate):
        return "candidate_is_proper_prefix"
    return "divergent"


def common_prefix_length(a, b):
    index = 0
    for left, right in zip(a, b):
        if left != right:
            break
        index += 1
    return index


def compact_candidate(candidate):
    return {
        "physical_key": physical_key(candidate), "attempt": candidate["attempt"],
        "seed": candidate["seed"], "input_tokens": candidate["input_tokens"],
        "output_tokens": candidate["output_tokens"],
        "raw_characters": len(candidate["raw"]),
        "source_characters": len(extracted_source(candidate["raw"])),
        "stop_reason": candidate["stop_reason"],
        "raw_sha256": candidate["raw_sha256"],
        "prompt_sha256": candidate["prompt_sha256"],
        "code_valid": candidate["receipt"]["code_valid"],
        "public_passed": candidate["receipt"]["passed"],
        "public_pass_count": candidate["receipt"]["pass_count"],
        "resource": candidate["receipt"]["resource"],
        "category": candidate["receipt"]["category"],
    }


def compare_raw(a, b):
    common = sorted(set(a["physical"]) & set(b["physical"]))
    records = []
    for key in common:
        left, right = a["physical"][key], b["physical"][key]
        match_context = all(left[field] == right[field]
                            for field in ("prompt_sha256", "seed", "sampled",
                                          "generation_batch_size"))
        records.append({
            "physical_key": key, "baseline": compact_candidate(left),
            "candidate": compact_candidate(right),
            "same_prompt": left["prompt_sha256"] == right["prompt_sha256"],
            "same_seed": left["seed"] == right["seed"],
            "same_sampling_mode": left["sampled"] == right["sampled"],
            "same_batch_size": left["generation_batch_size"] == right["generation_batch_size"],
            "matched_prompt_seed_sampling_batch": match_context,
            "same_raw": left["raw"] == right["raw"],
            "relation": prefix_relation(left["raw"], right["raw"]),
            "common_prefix_characters": common_prefix_length(left["raw"], right["raw"]),
            "baseline_token_cap_to_candidate_over_512": (
                left["stop_reason"] == "token_cap" and right["output_tokens"] > 512),
        })

    def summarize(rows):
        return {
            "matched_keys": len(rows), "equal_raw": sum(row["same_raw"] for row in rows),
            "changed_raw": sum(not row["same_raw"] for row in rows),
            "relations": dict(Counter(row["relation"] for row in rows)),
            "baseline_cap_then_over_512": sum(
                row["baseline_token_cap_to_candidate_over_512"] for row in rows),
        }

    return {
        "all_matched": summarize(records),
        "matched_prompt_seed_sampling_batch": summarize(
            [row for row in records if row["matched_prompt_seed_sampling_batch"]]),
        "changed_prompt_or_seed_or_sampling_or_batch": summarize(
            [row for row in records if not row["matched_prompt_seed_sampling_batch"]]),
        "baseline_only_physical_keys": sorted(set(a["physical"]) - set(b["physical"])),
        "candidate_only_physical_keys": sorted(set(b["physical"]) - set(a["physical"])),
        "matched_records": records,
        "interpretation": (
            "Comparisons use stripped decoded Unicode strings, not token IDs. "
            "A string prefix is consistent with continuation but cannot prove identical "
            "first-512-token generation. Changes to feedback can change later prompts. "
            "Distinct calls with identical output hashes remain distinct physical candidates."),
    }


def workflow_path(row, max_candidates):
    attempts = [compact_candidate(candidate) for candidate in row["attempts"]]
    return {
        "attempts": attempts, "actual_attempt_count": len(attempts),
        "selected_attempt": row["selected"]["attempt"],
        "public_passed": row["public_passed"], "full_passed": row["full_passed"],
        "total_output_tokens": sum(candidate["output_tokens"] for candidate in attempts),
        "total_input_tokens": sum(candidate["input_tokens"] for candidate in attempts),
        "stop": ("public_success" if attempts[-1]["public_passed"]
                 else "candidate_limit_exhausted"),
        "configured_max_candidates": max_candidates,
    }


def compare_runs(a, b, seed, resamples):
    require(a["protocol"]["data_sha256"] == b["protocol"]["data_sha256"],
            "Different task/test/reference data")
    for field in ("seed", "docker_image", "baseline_v5_sha256", "batch_size"):
        require(a["protocol"][field] == b["protocol"][field],
                f"Unexpected changed control: {field}")
    for field in ("max_candidates", "temperature", "top_p", "top_k",
                  "input_cap", "feedback_cap", "rng", "selection"):
        require(a["protocol"]["workflow"][field] == b["protocol"]["workflow"][field],
                f"Unexpected changed workflow control: {field}")
    for source in ("controller.py", "sandbox.py", "build_contracts.py"):
        require(a["protocol"]["source_hashes"][source] ==
                b["protocol"]["source_hashes"][source],
                f"Unexpected changed source control: {source}")
    require(a["info"]["model_hashes"] == b["info"]["model_hashes"],
            "Checkpoint receipt hashes differ")
    require(b["protocol"]["parent_protocol_sha256"] ==
            a["input_sha256"]["protocol.json"], "Incorrect parent protocol")
    arms, workflows = {}, {}
    for arm in ARMS:
        left = {row["id"]: row for row in a["arms"][arm]}
        right = {row["id"]: row for row in b["arms"][arm]}
        require(set(left) == set(right), f"{arm}: task mismatch")
        paired_outcomes = {}
        for outcome in ("public_passed", "full_passed"):
            paired_outcomes[outcome] = paired(
                {key: row[outcome] for key, row in left.items()},
                {key: row[outcome] for key, row in right.items()},
                seed, f"{arm}|{outcome}", resamples)
        source_exposure = {}
        for label, rows in (("baseline", left), ("candidate", right)):
            long_selected = [row for row in rows.values()
                             if len(extracted_source(row["selected"]["raw"])) > OLD_SOURCE_CAP]
            source_exposure[label] = {
                "selected_over_old_source_cap": len(long_selected),
                "selected_public_successes_over_old_source_cap": sum(
                    row["public_passed"] for row in long_selected),
                "selected_full_successes_over_old_source_cap": sum(
                    row["full_passed"] for row in long_selected),
                "selected_task_ids_over_old_source_cap": sorted(row["id"] for row in long_selected),
            }
        arms[arm] = {
            "baseline_metrics": a["arm_metrics"][arm],
            "candidate_metrics": b["arm_metrics"][arm],
            "paired": paired_outcomes, "selected_source_cap_exposure": source_exposure,
        }
        if "_workflow_" in arm:
            workflows[arm] = [
                {"id": key,
                 "baseline": workflow_path(left[key], a["protocol"]["workflow"]["max_candidates"]),
                 "candidate": workflow_path(right[key], b["protocol"]["workflow"]["max_candidates"])}
                for key in sorted(left)
            ]
    return {
        "schema_version": 1, "complete": True, "development_only": True,
        "confirmatory_claim": False, "promote": False,
        "scope": "Same 20 hand-authored development families; 13 dependent arms; frozen V5.",
        "baseline_budget": a["protocol"]["generation_budget"],
        "candidate_budget": b["protocol"]["generation_budget"],
        "baseline_cumulative_cap": a["protocol"]["workflow"]["total_generation_cap"],
        "candidate_cumulative_cap": b["protocol"]["workflow"]["total_generation_cap"],
        "bootstrap_base_seed": seed, "bootstrap_resamples": resamples,
        "validation": {
            "all_13_arms_and_20_tasks_complete": True,
            "recorded_public_and_withheld_checks_reconciled": True,
            "public_selection_policy_and_frozen_hashes_reconciled": True,
            "source_data_and_runner_hashes_verified": True,
            "same_model_receipt_hashes_and_v5_patch": True,
            "generation_journals": {"baseline": a["journal_validation"],
                                    "candidate": b["journal_validation"]},
            "candidate_execution_or_model_loading_by_analyzer": False,
        },
        "runs": {
            "baseline": {"directory": a["root"], "physical": physical_metrics(a),
                         "gpu": a["info"]["gpu"], "input_sha256": a["input_sha256"]},
            "candidate": {"directory": b["root"], "physical": physical_metrics(b),
                          "gpu": b["info"]["gpu"], "input_sha256": b["input_sha256"]},
        },
        "arms": arms, "raw_comparison": compare_raw(a, b),
        "workflow_paths": workflows,
        "analysis_script_sha256": sha_file(Path(__file__)),
        "limitations": [
            "Repeated evaluation of the same 20 development families is not independent confirmation.",
            "Full success requires all three public and all four withheld checks for the public-selected candidate; these fixed checks do not establish general correctness.",
            "Each arm is paired by task. Arms are dependent and must not be pooled as 260 independent observations.",
            "McNemar p-values and paired percentile-bootstrap intervals are exploratory and unadjusted for multiple comparisons.",
            "The source-character cap also changes from 12000 to 262144. Selected successes over the old cap expose this compatibility change; observed histories cannot establish a counterfactual feedback policy under the old gate.",
            "Decoded-text prefixes cannot certify token-prefix identity; original generated token IDs were not retained.",
            "Physical counts deduplicate only explicitly reused workflow initials. Recorded output-token counts include EOS but exclude padding after EOS; they are not GPU FLOP estimates.",
            "Generation time sums deduplicated per-candidate allocated batch time, not repeated whole-batch time. Runner wall time includes other work.",
            "The analyzer verifies stored receipts and hashes; it does not reexecute generated code or independently rehash checkpoint weight files.",
            "This rerun creates no new weight-transfer method, donor mapping, weight patch, or independent V11 result.",
        ],
    }


def fmt_number(value):
    return f"{value:,.2f}" if isinstance(value, float) else f"{value:,}"


def markdown(report):
    base = report["runs"]["baseline"]["physical"]
    new = report["runs"]["candidate"]["physical"]
    lines = [
        "# 512-token versus 32k development comparison", "",
        "Both runs are complete and their recorded receipts, public selections, hashes, "
        "and generation accounting passed this independent CPU analysis. "
        "**This is a development-only comparison on the same 20 task families.**", "",
        f"Generation limits: {report['baseline_budget']:,} versus "
        f"{report['candidate_budget']:,} new tokens per attempt; up to "
        f"{report['candidate_cumulative_cap']:,} across three workflow attempts.", "",
        "## Selected outcomes by arm", "",
        "Public success means all three public checks pass. Full success additionally "
        "requires all four withheld checks. Wins and losses below compare 32k with 512 "
        "on the same task; intervals are paired task-bootstrap intervals.", "",
        "| Arm | Public 512 / 32k | Full 512 / 32k | Full wins / losses | Delta pp | 95% CI pp | Exact McNemar p |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for arm, result in report["arms"].items():
        public, full = result["paired"]["public_passed"], result["paired"]["full_passed"]
        low, high = full["paired_bootstrap_ci95_pp"]
        lines.append(
            f"| {arm} | {public['baseline_successes']}/20 / {public['candidate_successes']}/20 "
            f"| {full['baseline_successes']}/20 / {full['candidate_successes']}/20 "
            f"| {full['wins']} / {full['losses']} | {full['delta_pp']:+.1f} "
            f"| [{low:.1f}, {high:.1f}] | {full['exact_mcnemar_two_sided_p']:.5g} |")
    lines += ["", "### Public-outcome paired statistics", "",
              "| Arm | Wins / losses / ties | Delta pp | 95% CI pp | Exact McNemar p |",
              "| --- | ---: | ---: | --- | ---: |"]
    for arm, result in report["arms"].items():
        value = result["paired"]["public_passed"]
        low, high = value["paired_bootstrap_ci95_pp"]
        lines.append(f"| {arm} | {value['wins']} / {value['losses']} / {value['ties']} "
                     f"| {value['delta_pp']:+.1f} | [{low:.1f}, {high:.1f}] "
                     f"| {value['exact_mcnemar_two_sided_p']:.5g} |")
    lines += ["", "## Physical generation accounting", "",
              "Shared workflow initials are counted once. Distinct factorial or retry "
              "calls are retained even when their outputs are identical.", "",
              "| Metric | 512 | 32k |", "| --- | ---: | ---: |"]
    for key in ("logical_candidate_uses", "physical_generated_candidates",
                "shared_initial_uses_removed", "model_generate_calls_from_complete_batch_sizes",
                "over_512_output_tokens", "deduplicated_allocated_generation_seconds",
                "runner_wall_seconds", "reported_peak_allocated_mib"):
        lines.append(f"| {key.replace('_', ' ')} | {fmt_number(base[key])} | {fmt_number(new[key])} |")
    for key in ("eos", "token_cap", "other_stop"):
        lines.append(f"| stop: {key} | {base['stop_reasons'].get(key, 0)} "
                     f"| {new['stop_reasons'].get(key, 0)} |")
    for field in ("output_tokens", "input_tokens", "decoded_raw_characters",
                  "extracted_source_characters"):
        for stat in ("total", "median", "p95", "max"):
            lines.append(f"| {field.replace('_', ' ')}: {stat} "
                         f"| {fmt_number(base[field][stat])} | {fmt_number(new[field][stat])} |")
    lines += ["", "## Source-cap compatibility", "",
              "The admissible extracted source grew from 12,000 to 262,144 characters. "
              "The counts below measure observed exposure. Replacing a long candidate's "
              "receipt with an old-gate rejection could change subsequent feedback and "
              "stopping, so this is not a reconstructed old-gate workflow.", "",
              "| Physical candidate measure | 512 | 32k |", "| --- | ---: | ---: |"]
    for key in ("extracted_sources_over_old_limit", "over_old_limit_and_code_valid",
                "over_old_limit_and_public_pass"):
        lines.append(f"| {key.replace('_', ' ')} "
                     f"| {base['source_cap_compatibility'][key]} "
                     f"| {new['source_cap_compatibility'][key]} |")
    exposed = [(arm, value["selected_source_cap_exposure"]["candidate"])
               for arm, value in report["arms"].items()
               if value["selected_source_cap_exposure"]["candidate"]["selected_over_old_source_cap"]]
    lines.append("")
    if not exposed:
        lines.append("No 32k selected candidate exceeds the old source cap.")
    else:
        lines += ["| 32k arm | Long selected candidates | Public successes | Full successes |",
                  "| --- | ---: | ---: | ---: |"]
        for arm, exposure in exposed:
            lines.append(f"| {arm} | {exposure['selected_over_old_source_cap']} "
                         f"| {exposure['selected_public_successes_over_old_source_cap']} "
                         f"| {exposure['selected_full_successes_over_old_source_cap']} |")
    raw = report["raw_comparison"]
    lines += ["", "## Matched physical outputs", "", raw["interpretation"], "",
              "| Stratum | Matched | Identical raw | Changed raw | Old cap then >512 tokens |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label in ("all_matched", "matched_prompt_seed_sampling_batch",
                  "changed_prompt_or_seed_or_sampling_or_batch"):
        value = raw[label]
        lines.append(f"| {label.replace('_', ' ')} | {value['matched_keys']} "
                     f"| {value['equal_raw']} | {value['changed_raw']} "
                     f"| {value['baseline_cap_then_over_512']} |")
    lines += ["", f"Baseline-only physical keys: {len(raw['baseline_only_physical_keys'])}. "
              f"32k-only physical keys: {len(raw['candidate_only_physical_keys'])}.",
              "", "Decoded-text relations among all matched keys:", ""]
    for relation, count in sorted(raw["all_matched"]["relations"].items()):
        lines.append(f"- {relation.replace('_', ' ')}: {count}.")
    lines += ["", "## Actual workflow paths", "",
              "Each token list records the generated-token length of every attempt actually "
              "made. Public-count lists show passes out of three. The selected attempt is "
              "chosen by the frozen public policy; full success is checked afterward.", ""]
    for arm, paths in report["workflow_paths"].items():
        lines += [f"### {arm}", "",
                  "| Task | Attempt tokens 512 → 32k | Public counts 512 → 32k | Selected 512 → 32k | Full 512 → 32k |",
                  "| --- | --- | --- | ---: | --- |"]
        for path in paths:
            left, right = path["baseline"], path["candidate"]
            def sequence(side, field):
                return ", ".join(str(item[field]) for item in side["attempts"])
            lines.append(
                f"| {path['id']} | [{sequence(left, 'output_tokens')}] → "
                f"[{sequence(right, 'output_tokens')}] "
                f"| [{sequence(left, 'public_pass_count')}] → [{sequence(right, 'public_pass_count')}] "
                f"| {left['selected_attempt']} → {right['selected_attempt']} "
                f"| {left['full_passed']} → {right['full_passed']} |")
        lines.append("")
    lines += ["## Interpretation limits", ""]
    lines += [f"- {text}" for text in report["limitations"]]
    lines += ["", "## Reproducibility", "",
              f"- Paired bootstrap: {report['bootstrap_resamples']:,} resamples; base seed "
              f"{report['bootstrap_base_seed']}; stable SHA-256-derived per-arm/outcome seeds.",
              "- Full hashes of every consumed run artifact and the analysis script are in the JSON report.",
              "- Detailed per-candidate raw comparisons, source lengths, workflow receipts, and winning/losing task IDs are in the JSON report.",
              ""]
    return "\n".join(lines)


def self_test():
    ids = [str(i) for i in range(6)]
    zero = dict.fromkeys(ids, False)
    one = dict.fromkeys(ids, True)
    tied = paired(zero, zero, 7, "ties", 200)
    require(tied["delta_pp"] == 0 and tied["paired_bootstrap_ci95_pp"] == [0, 0]
            and tied["exact_mcnemar_two_sided_p"] == 1, "tie statistics")
    won = paired(zero, one, 7, "wins", 200)
    require(won["wins"] == 6 and won["exact_mcnemar_two_sided_p"] == .03125
            and won["paired_bootstrap_ci95_pp"] == [100, 100], "exact McNemar")
    balanced_a = {key: i % 2 == 0 for i, key in enumerate(ids)}
    balanced_b = {key: not value for key, value in balanced_a.items()}
    balanced = paired(balanced_a, balanced_b, 7, "balanced", 200)
    require(balanced["delta_pp"] == 0 and balanced["exact_mcnemar_two_sided_p"] == 1,
            "balanced statistics")
    require(balanced == paired(balanced_a, balanced_b, 7, "balanced", 200),
            "deterministic bootstrap")
    for left, right, expected in (
        ("abc", "abc", "equal"), ("abc", "abcd", "baseline_is_proper_prefix"),
        ("abcd", "abc", "candidate_is_proper_prefix"), ("abc", "abd", "divergent"),
        ("", "", "both_empty"), ("", "x", "baseline_empty"), ("x", "", "candidate_empty"),
    ):
        require(prefix_relation(left, right) == expected, "prefix classification")
    require(common_prefix_length("abéX", "abéY") == 3, "Unicode prefix length")
    require(len(extracted_source("x" * 11999)) == 12000 and
            len(extracted_source("x" * 12000)) == 12001, "source cap boundary")
    fenced = chr(96) * 3 + "python\nx=1\n" + chr(96) * 3
    require(extracted_source(fenced) == "x=1\n", "source fence extraction")
    shared = {"id": "task", "arm": "original_workflow_feedback",
              "attempt": 1, "shared_initial": True, "raw": "same"}
    restarted = dict(shared, arm="original_workflow_restart")
    first = {"id": "task", "arm": "original_factorial_fresh_none",
             "attempt": 1, "raw": "same"}
    second = dict(first, arm="original_factorial_fresh_feedback")
    fixture = {item["arm"]: [{"attempts": [item]}]
               for item in (shared, restarted, first, second)}
    physical, _ = collect_physical(fixture)
    require(len(physical) == 3, "deduplicate only shared initials")
    fixture["original_workflow_restart"][0]["attempts"][0] = dict(restarted, raw="changed")
    try:
        collect_physical(fixture)
    except ComparisonError:
        pass
    else:
        raise ComparisonError("inconsistent shared candidate was not rejected")
    print(json.dumps({"self_test": "passed",
                      "checks": ["paired ties", "exact McNemar", "paired bootstrap determinism",
                                 "decoded prefix/Unicode/empty cases", "source extraction boundary",
                                 "shared-only deduplication", "conflicting shared candidate rejection"]}))


def write_reports(report, directory):
    # Called only after both complete runs and every validation have succeeded.
    payloads = {
        "BUDGET_COMPARISON.json": json.dumps(report, ensure_ascii=False, indent=2,
                                            sort_keys=True) + "\n",
        "BUDGET_COMPARISON.md": markdown(report),
    }
    for name, content in payloads.items():
        destination = directory / name
        require(not destination.exists() or destination.read_text(encoding="utf-8") == content,
                f"Refusing to replace an existing different report: {destination}")
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        destination = directory / name
        if not destination.exists():
            temporary = directory / (name + ".tmp")
            with temporary.open("x", encoding="utf-8") as stream:
                stream.write(content)
            temporary.replace(destination)
    return [str(directory / name) for name in payloads]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--candidate", type=Path, default=HERE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--validate-baseline", action="store_true",
                        help="Validate completed baseline and print CPU metrics; write nothing.")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate/compare both completed runs; print summary and write nothing.")
    args = parser.parse_args()
    try:
        require(args.bootstrap_resamples >= 100, "Need at least 100 bootstrap resamples")
        if args.self_test:
            self_test()
            return 0
        if args.validate_baseline:
            baseline = load_run(args.baseline, 512)
            print(json.dumps({"baseline_validation": "passed",
                              "metrics": physical_metrics(baseline)}, indent=2))
            return 0
        # Gate before report construction or any output-directory mutation.
        completed(args.candidate)
        completed(args.baseline)
        baseline = load_run(args.baseline, 512)
        candidate = load_run(args.candidate, 32768, require_journals=True)
        report = compare_runs(baseline, candidate, args.seed, args.bootstrap_resamples)
        result = {"complete": True, "development_only": True,
                  "physical_candidates_512": len(baseline["physical"]),
                  "physical_candidates_32k": len(candidate["physical"]),
                  "matched_raw_summary": report["raw_comparison"]["all_matched"]}
        if not args.check_only:
            result["reports"] = write_reports(
                report, args.output_dir or args.candidate / "runs")
        print(json.dumps(result, indent=2))
        return 0
    except (ComparisonError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Comparison not written: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
