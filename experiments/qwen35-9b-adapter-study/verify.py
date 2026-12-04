"""Verify cohort hashes and recompute the main results without model inference."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("coding", "logic", "math", "reasoning")


def read(name):
    return json.loads((ROOT / name).read_text())


def checked(path, expected, compressed=False):
    raw = (ROOT / path).read_bytes()
    if compressed:
        raw = gzip.decompress(raw)
    assert hashlib.sha256(raw).hexdigest() == expected, path
    rows = json.loads(raw)
    assert len({row["id"] for row in rows}) == len(rows), path
    return rows


def pair(diff, rng, samples):
    counts = np.bincount(diff + 1, minlength=3)
    distribution = rng.multinomial(len(diff), counts / len(diff), size=samples)
    drawn = (distribution[:, 2] - distribution[:, 0]) / len(diff)
    return {"delta": float(diff.mean()), "ci95": np.quantile(drawn, [.025, .975]).tolist(),
            "wins": int(counts[2]), "losses": int(counts[0])}, drawn


def verdict_array(rows, source):
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert set(ids) == {row["id"] for row in source}
    assert all(type(row["passed"]) is bool for row in rows)
    index = {row["id"]: int(row["passed"]) for row in rows}
    return np.array([index[row["id"]] for row in source])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, help="Verify the selected checkpoint's original SHA-256")
    args = cli.parse_args()
    pilot = {}
    for name, receipt in read("data/manifest.json")["splits"].items():
        pilot[name] = checked(f"data/{name}.json", receipt["sha256"])
        assert len(pilot[name]) == receipt["count"]
    for name, receipt in read("data/width_manifest.json")["splits"].items():
        cohort = checked(f"data/width_{name}.json", receipt["sha256"])
        assert len(cohort) == receipt["count"]
        evidence = "diagnostic" if name == "diagnosis" else "evaluated"
        records = read(f"evidence/width_{evidence}_verdicts.json")
        category = np.array([row["category"] for row in cohort])
        observed = {arm: {cat: int(verdict_array(rows, cohort)[category == cat].sum())
                          for cat in CATEGORIES} for arm, rows in records.items()}
        assert observed == read("evidence/width_final.json")[name]
        if name == "evaluation":
            chosen = verdict_array(records["w64_answer_only"], cohort)
            base = verdict_array(records["frozen_9b"], cohort)
            effect, _ = pair((chosen - base)[category == "coding"], np.random.default_rng(435905026), 16000)
            assert effect == {"delta": .11, "ci95": [.02, .20], "wins": 16, "losses": 5}
            print("Selected checkpoint coding", observed["w64_answer_only"]["coding"], "vs",
                  observed["frozen_9b"]["coding"], effect)

    records = read("evidence/pilot_verdicts.json")
    scores = {name: int(verdict_array(rows, pilot["sealed"]).sum()) for name, rows in records.items()}
    assert scores == {"base": 190, "answer_only": 205, "mri": 207, "shuffled": 207}
    print("250-task pilot", scores)

    records = read("evidence/teacher_verdicts.json")
    names = ("confirm_base", "confirm_base_replay", "confirm_selected", "confirm_matched")
    base, repeat, selected, matched = (verdict_array(records[name], pilot["confirm"]) for name in names)
    teacher = read("evidence/teacher_summary.json")
    assert [int(arm.sum()) for arm in (base, repeat, selected, matched)] == [41, 45, 43, 39]
    assert int((base == repeat).sum()) == teacher["baseline_repeat_agreement"] == 60
    for name, diff in (("base_drop", base - selected), ("matched_gap", matched - selected)):
        draws = np.random.default_rng(64192026).choice(diff, size=(16000, len(diff))).mean(axis=1)
        assert teacher[name] == {"delta": float(diff.mean()), "ci95": np.quantile(draws, [.025,.975]).tolist()}
    assert teacher["qualified"] is False
    print("Teacher causality gate failed", teacher["base_drop"], teacher["matched_gap"])

    cohort = checked("data/eval40000.json.gz", read("data/eval40000_manifest.json")["sha256"], True)
    assert len(cohort) == 40000
    records = read("evidence/eval40000_verdicts.json")
    assert all(len(value) == len(cohort) and set(value) <= {"0", "1"} for value in records.values())
    answer, mri = (np.fromiter(map(int, records[arm]), dtype=np.int8) for arm in ("answer_only", "mri"))
    reported = read("evidence/eval40000_final.json")
    category = np.array([row["category"] for row in cohort])
    rng = np.random.default_rng(435904026)
    strata = []
    for cat in CATEGORIES:
        select = category == cat
        effect, samples = pair((mri - answer)[select], rng, 100000)
        archived = reported["by_category"][cat]
        assert (int(answer[select].sum()), int(mri[select].sum()), int(select.sum())) == (
            archived["answer_only"], archived["mri"], archived["total"])
        expected = archived["mri_minus_answer_only"]
        assert [effect[k] for k in ("delta", "ci95", "wins", "losses")] == [
            expected[k] for k in ("delta", "ci95", "mri_only", "answer_only")]
        strata.append(samples)
    overall = reported["overall"]
    assert (int(answer.sum()), int(mri.sum())) == (overall["answer_only"], overall["mri"]) == (13771, 13812)
    assert np.quantile(np.mean(strata, axis=0), [.025,.975]).tolist() == overall["mri_minus_answer_only"]["ci95"]
    print("40,000-task pilot comparison", overall)
    if args.weights:
        receipt = read("evidence/width_w64_answer_only.fit.json")
        with args.weights.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["sha256"]
        print("Selected adapter SHA-256 verified")


if __name__ == "__main__":
    main()
