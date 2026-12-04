"""Audit the paired V20 verdicts and summarize the held-out experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from protocol import atomic_json, frozen_rows

BASE = "frozen_9b"
CONTROL = "answer_only"
V20 = "solver_steps"
ARMS = (BASE, CONTROL, V20)
SPLITS = ("development", "holdout", "structural_holdout")
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def paired(rows, arm, comparator):
    differences = {}
    for split, streams in rows.items():
        for left, right in zip(streams[arm], streams[comparator], strict=True):
            assert left["id"] == right["id"]
            differences.setdefault((split, left["family"]), []).append(int(left["correct"]) - int(right["correct"]))
    totals = np.array([value for group in differences.values() for value in group])
    rng = np.random.default_rng(20261205)
    draws = np.zeros(20000)
    for group in differences.values():
        counts = np.bincount(np.asarray(group) + 1, minlength=3)
        bootstrap = rng.multinomial(len(group), counts / len(group), size=len(draws))
        draws += bootstrap[:, 2] - bootstrap[:, 0]
    lower, upper = np.percentile(draws / len(totals) * 100, [2.5, 97.5])
    return {"difference_pp": float(totals.mean() * 100), "ci95_pp": [float(lower), float(upper)],
            "wins": int((totals == 1).sum()), "losses": int((totals == -1).sum())}


def scores(rows):
    return {"correct": sum(row["correct"] for row in rows), "total": len(rows),
            "parsed": sum(row["parsed"] for row in rows), "valid_steps": sum(row["valid_steps"] for row in rows),
            "offered_steps": sum(row["has_steps"] for row in rows), "at_cap": sum(row["hit_cap"] for row in rows),
            "mean_generated_tokens": sum(row["generated_tokens"] for row in rows) / len(rows),
            "by_family": {family: {"correct": sum(row["correct"] and row["family"] == family for row in rows), "total": n}
                          for family, n in Counter(row["family"] for row in rows).items()}}


def completion_comparison(splits, comparator):
    pairs = [(a, b) for stream in splits.values()
             for a, b in zip(stream[V20], stream[comparator], strict=True)]
    common = [(a, b) for a, b in pairs if a["parsed"] and b["parsed"]]
    return {
        "both_parseable": len(common),
        "v20_correct_on_both_parseable": sum(a["correct"] for a, _ in common),
        "comparator_correct_on_both_parseable": sum(b["correct"] for _, b in common),
        "v20_correct_comparator_unparseable": sum(a["correct"] and not b["parsed"] for a, b in pairs),
        "comparator_correct_v20_unparseable": sum(b["correct"] and not a["parsed"] for a, b in pairs),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--verify", action="store_true", help="Compare with the archived report without writing")
    args = cli.parse_args()
    run = args.run
    config = read(run / "evaluation_config.json")
    checkpoint = {arm: read(run / arm / "train_receipt.json") for arm in (CONTROL, V20)}
    manifests = read(ROOT / "curriculum/manifest.json")
    results = {}
    for split in SPLITS:
        original = frozen_rows(ROOT / "curriculum", split)
        results[split] = {}
        for arm in ARMS:
            result = read(run / arm / f"{split}_{config['prompt']}.json")
            expected = None if arm == BASE else checkpoint[arm]["sha256"]
            params = result["inputs"]
            assert params["weights_sha256"] == expected and params["split_sha256"] == manifests[split]["sha256"]
            assert params["arm"] == arm and params["prompt"] == config["prompt"]
            assert params["token_limit"] == config["token_limit"] and params["batch_size"] == config["batch_size"]
            verdicts = result["predictions"]
            assert [(row["id"], row["family"], row["category"]) for row in verdicts] == [
                (row["id"], row["family"], row["category"]) for row in original]
            assert result["correct"] == sum(row["correct"] for row in verdicts)
            assert all(not row["valid_steps"] or (row["parsed"] and row["correct"]) for row in verdicts)
            results[split][arm] = verdicts

    final = {split: streams for split, streams in results.items() if split != "development"}
    comparisons = {}
    for label, subset in list(final.items()) + [("combined", final)]:
        if label != "combined":
            subset = {label: subset}
        comparisons[label] = {f"{arm}_minus_{other}": paired(subset, arm, other)
                              for arm, other in ((V20, BASE), (V20, CONTROL), (CONTROL, BASE))}
    summary = {
        "version": "v20", "evaluation_config": config,
        "splits": {split: {arm: scores(predictions) for arm, predictions in streams.items()}
                   for split, streams in results.items()},
        "combined": {arm: scores([row for streams in final.values() for row in streams[arm]]) for arm in ARMS},
        "paired": comparisons,
        "completion_comparison": {arm: completion_comparison(final, arm) for arm in (BASE, CONTROL)},
        "checkpoint_sha256": {arm: receipt["sha256"] for arm, receipt in checkpoint.items()},
        "preservation": read(run / "preservation.json"),
    }
    if args.verify:
        if read(run / "summary.json") != summary:
            raise ValueError("Recomputed summary differs from archived results")
    else:
        atomic_json(run / "summary.json", summary)
    print(json.dumps({arm: {key: metrics[key] for key in ("correct", "total", "valid_steps", "at_cap")}
                      for arm, metrics in summary["combined"].items()}, indent=2))


if __name__ == "__main__":
    main()
