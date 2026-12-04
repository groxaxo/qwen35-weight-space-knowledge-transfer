#!/usr/bin/env python3
"""Recompute task counts and paired intervals from the released verdicts."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
ARMS = ("v5", "mri", "answer_only", "shuffled", "teacher")


def cohort(name, arms, tasks, grouped=False):
    with (EVIDENCE / f"{name}.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        category = "order" if grouped else "kind"
        assert reader.fieldnames == ["task", category, *arms], name

    decisions = 2 if grouped else 1
    assert len(rows) == tasks * decisions, name
    assert [int(row["task"]) for row in rows] == [
        task for task in range(1, tasks + 1) for _ in range(decisions)
    ], name
    if grouped:
        assert [row["order"] for row in rows] == ["1", "2"] * tasks, name
    else:
        assert sorted(row["kind"] for row in rows) == (
            ["repair"] * (tasks // 2) + ["synthesis"] * (tasks // 2)
        ), name
    assert all(row[arm] in {"0", "1"} for row in rows for arm in arms), name
    return rows


def paired(rows, left, right, bootstrap):
    decisions = np.array([int(row[left]) - int(row[right]) for row in rows])
    clusters = decisions.reshape(-1, bootstrap["decisions_per_task"]).mean(axis=1)
    rng = np.random.default_rng(bootstrap["seed"])
    draws = rng.choice(clusters, size=(bootstrap["draws"], len(clusters))).mean(axis=1)
    return (
        clusters.mean(), np.quantile(draws, [0.025, 0.975]),
        int((clusters > 0).sum()), int((clusters < 0).sum()),
    )


def check_paired(rows, left, right, bootstrap, expected):
    effect, interval, wins, losses = paired(rows, left, right, bootstrap)
    constrained = bootstrap["decisions_per_task"] == 2
    names = ("effect", "tasks_improved", "tasks_regressed") if constrained else (
        "delta", "wins", "losses"
    )
    effect_key, wins_key, losses_key = names
    np.testing.assert_allclose(effect, expected[effect_key], rtol=0, atol=1e-12)
    np.testing.assert_allclose(interval, expected["ci95"], rtol=0, atol=1e-12)
    assert (wins, losses) == (expected[wins_key], expected[losses_key]), (left, right)


def counts(rows, arms):
    return {arm: sum(int(row[arm]) for row in rows) for arm in arms}


def audit_freeform(name, summary, bootstrap, tasks):
    rows = cohort(f"{name}-final" + ("-strict" if name == "reuse" else ""), ARMS, 250)
    assert counts(rows, ARMS) == {arm: summary["scores"][arm]["passed"] for arm in ARMS}
    for kind in ("repair", "synthesis"):
        family = [row for row in rows if row["kind"] == kind]
        assert counts(family, ARMS) == {
            arm: summary["scores"][arm]["modes"][kind]["passed"] for arm in ARMS
        }
    for arm, effect in summary["paired"].items():
        check_paired(rows, "mri", arm, bootstrap, effect)
    if name == "reuse":
        normalized = cohort("reuse-final-normalized", ARMS, 250)
        assert counts(normalized, ARMS) == {
            arm: summary["format_sensitivity"][arm]["passed"] for arm in ARMS
        }
        for arm, effect in summary["format_sensitivity_paired"].items():
            check_paired(normalized, "mri", arm, bootstrap, effect)

    teacher_arms = ("base", "selected", "matched")
    teacher = cohort(f"{name}-confirm", teacher_arms, tasks)
    confirmation = summary["teacher_confirmation"]
    assert counts(teacher, teacher_arms) == {arm: confirmation[arm] for arm in teacher_arms}
    for left, measure in (("base", "base_drop"), ("matched", "matched_gap")):
        check_paired(teacher, left, "selected", bootstrap, confirmation[measure])
    qualifies = (
        confirmation["base_drop"]["delta"] >= 0.05
        and confirmation["base_drop"]["ci95"][0] > 0
        and confirmation["matched_gap"]["ci95"][0] > 0
    )
    assert qualifies is confirmation["replicated"] is False
    assert summary["ordinary_v5"]["normal_v5_exact"] and summary["ordinary_v5"]["legacy_cases"] == 84
    assert not summary["coding_gain_confirmed"]


def main():
    metadata = json.loads((EVIDENCE / "receipts.json").read_text())
    constrained = metadata["constrained"]
    grouped = metadata["bootstrap"]["constrained"]
    independent = metadata["bootstrap"]["freeform"]

    constrained_arms = (*ARMS, "bottleneck_off")
    rows = cohort("constrained-final", constrained_arms, 250, grouped=True)
    assert counts(rows, constrained_arms) == {
        "v5": 250, "mri": 327, "answer_only": 250, "shuffled": 288, "teacher": 323, "bottleneck_off": 250
    }
    for row in rows:
        assert row["v5"] == row["bottleneck_off"]
    for public, original in (("v5", "v5"), ("answer_only", "answer_only"), ("shuffled", "shuffled_features")):
        check_paired(rows, "mri", public, grouped, constrained["student"]["paired_comparisons"][original])

    teacher_arms = ("base", "selected", "matched", "rescue", "copy_base", "copy_selected",
                    "options_base", "options_selected")
    teacher = cohort("constrained-confirm", teacher_arms, 80, grouped=True)
    assert list(counts(teacher, teacher_arms).values()) == [110, 86, 109, 110, 160, 160, 88, 89]
    for row in teacher:
        assert row["base"] == row["rescue"]
    for left, effect in (("base", "base_drop"), ("matched", "matched_gap")):
        check_paired(teacher, left, "selected", grouped, constrained["teacher"][effect])

    audit_freeform("reuse", metadata["reuse"], independent, 48)
    audit_freeform("localized", metadata["localized"], independent, 64)
    screen = cohort("localized-screen", ("base", "coding", "specific"), 24)
    screen_summary = metadata["localized_screen"]
    assert counts(screen, ("base", "coding", "specific")) == {"base": 16, "coding": 15, "specific": 16}
    for arm, result in screen_summary["candidates"].items():
        check_paired(screen, "base", arm, independent, result["drop"])
    winner = max(("specific", "coding"), key=lambda arm: screen_summary["candidates"][arm]["drop"]["delta"])
    assert winner == screen_summary["winner"]

    groups = metadata["channel_groups"]
    selected = {}
    for experiment in ("constrained", "localized"):
        selected[experiment] = set()
        for layer, channel_ids in groups[experiment]["selected"].items():
            matched = groups[experiment]["matched"][layer]
            assert len(set(channel_ids)) == len(set(matched)) == 64
            assert not set(channel_ids).intersection(matched)
            assert all(0 <= channel < 9216 for channel in channel_ids + matched)
            selected[experiment].update((layer, channel) for channel in channel_ids)
        assert len(selected[experiment]) == 256
    assert len(selected["constrained"] & selected["localized"]) == 6
    print("Verified 750 final tasks, eight verdict files, paired intervals, and neuron-group overlap.")


if __name__ == "__main__":
    main()
