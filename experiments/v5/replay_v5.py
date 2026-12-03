#!/usr/bin/env python3
"""Evaluate the SAVED V5 patch in a newly prepared workspace.

This opt-in GPU replay utility is supplied for reproduction. It was not run on
a GPU during the publication audit. It does not retrain or modify model files.
Use --include-teacher to reproduce the teacher comparison arm as well.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-teacher", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / "reference_v5/MANIFEST.json").is_file():
        parser.error("First run prepare_reproduction.py, then run this copied script in the new workspace.")
    output = root / "runs/replay_results.json"
    receipt_path = root / "runs/replay_receipt.json"
    if output.exists() or receipt_path.exists():
        parser.error("Replay output already exists; prepare another empty workspace to retain previous results.")
    # Model dependencies are imported only after explicit GPU invocation.
    import gc
    import torch
    import run_v5 as v5

    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The recorded protocol requires one visible NVIDIA RTX 3090.")
    torch.manual_seed(v5.SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    reference = root / "reference_v5"
    frozen = v5.read_json(reference / "runs/frozen_selection.json")
    protocol = v5.read_json(root / "protocol.json")
    for name, expected in protocol["input_sha256"].items():
        if v5.digest(root / name) != expected:
            raise RuntimeError(f"Input hash differs from original: {name}")
    patch = reference / "runs" / frozen["candidate"]["artifact"]
    if v5.digest(patch) != frozen["candidate"]["sha256"]:
        raise RuntimeError("Saved V5 patch checksum mismatch")
    v3_selection = v5.read_json(root / "source_v3/runs/selection.json")
    v3_patch = root / "source_v3" / v3_selection["selected"]["artifact"]
    v4_selection = v5.read_json(root / "source_v4/frozen_selection.json")
    v4_patch = root / "source_v4/candidates" / (v4_selection["candidate"] + ".npz")
    imported = v5.read_json(reference / "runs/import_receipt.json")
    if v5.digest(v3_patch) != imported["v3_patch"] or v5.digest(v4_patch) != imported["v4_patch"]:
        raise RuntimeError("Imported baseline patch checksum mismatch")
    cases = v5.read_json(root / "sealed_test.json")["cases"]
    corpus = root / "source_v3/data/sealed/generic_test.jsonl"
    model, tokenizer = v5.load_model("student08b")
    base = v5.snapshot(model)
    actual_hashes = {name: v5.wsha(value) for name, value in base.items()}
    if actual_hashes != frozen["base_weight_hashes"]:
        raise RuntimeError("Student last-layer weights differ from the original run")
    result = v5.score_arms(model, tokenizer, base,
                          [("base", None), ("v3", v3_patch), ("v4", v4_patch), ("v5", patch)],
                          cases, corpus, output)
    if v5.apply(model, base) != actual_hashes:
        raise RuntimeError("In-memory restoration check failed")
    del model, tokenizer, base
    gc.collect()
    torch.cuda.empty_cache()
    if args.include_teacher:
        teacher, tokenizer = v5.load_model("teacher4b")
        teacher_result = v5.evaluate(teacher, tokenizer, cases, "teacher_4b")
        teacher_result["ppl"] = v5.perplexity(teacher, tokenizer, corpus)
        result["arms"]["teacher_4b"] = teacher_result
        v5.atomic_json(output, result)
        del teacher, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    original = v5.read_json(reference / "runs/final_results.json")
    comparisons = {}
    for arm, actual in result["arms"].items():
        expected = original["arms"][arm]
        fields = ("id", "output", "correct", "secondary_alias_match")
        actual_rows = [{k: row[k] for k in fields} for row in actual["predictions"]]
        expected_rows = [{k: row[k] for k in fields} for row in expected["predictions"]]
        comparisons[arm] = {"raw_outputs_and_scores_identical": actual_rows == expected_rows,
                            "counts_identical": actual["counts"] == expected["counts"],
                            "recorded_perplexity": expected["ppl"]["ppl"],
                            "replay_perplexity": actual["ppl"]["ppl"],
                            "perplexity_relative_difference": actual["ppl"]["ppl"] / expected["ppl"]["ppl"] - 1}
    exact = all(row["raw_outputs_and_scores_identical"] and row["counts_identical"]
                for row in comparisons.values())
    receipt = {"complete": True, "new_process_saved_patch_evaluation": True,
               "teacher_included": args.include_teacher, "comparisons": comparisons,
               "all_evaluated_outputs_identical": exact, "patch_sha256": v5.digest(patch),
               "results_sha256": v5.digest(output), "torch": torch.__version__,
               "transformers": v5.transformers.__version__,
               "scope": "The new run must be inspected before claiming independent replay. No training was run."}
    v5.atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())
