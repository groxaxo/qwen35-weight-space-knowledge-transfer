"""Verify the archived scores from text on CPU without the model or adapters."""
from collections import Counter

from consensus import simulate
from design import ROOT, RUN, check, read, sha
from evaluate import REGISTRATION, analyze, grade_one, read_raw
from probe_score import P, score
from tasks import fresh


def verify_checksums():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and name not in seen, name)
        check(sha(path) == digest, name)
        seen.add(name)
    check("run/protocol.json" in seen, "missing protocol checksum")
    return len(seen)


def main():
    checked = verify_checksums()
    protocol = read(RUN / "protocol.json")
    check(sha(RUN / "protocol.json") == REGISTRATION, "registration differs")
    keys, raw, audit = read_raw(protocol)
    questions = {row["id"]: row for row in read(RUN / "questions.json")}
    frozen_fresh = {row["id"]: row for row in keys if row["split"] == "fresh"}
    generated = fresh()
    check(len(generated) == len(frozen_fresh) == 240)
    for row in generated:
        question = questions[row["id"]]
        check(question["question"] == row["question"] and question["form"] == row["form"])
        check(frozen_fresh[row["id"]] == {k: v for k, v in row.items() if k != "question"})

    attempts = sum(len(arms) for arms in raw.values())
    check(attempts == 4400 and Counter(row["split"] for row in keys) == {"fresh": 240, "bbh": 200})
    check(audit == read(RUN / "audit.json"), "raw generation audit differs")
    graded = [grade_one(row, raw[row["id"]]) for row in keys]
    check(graded == read(RUN / "scored.json"), "per-question grades differ")
    result = analyze(graded, protocol)
    check(result == read(RUN / "results.json"), "paired statistics differ")
    check(simulate(graded) == read(RUN / "consensus.json"), "voting replay differs")
    probe = score(P / "cpu_margins.json", persist=False)
    check(probe == read(P / "cpu_margins_report.json"), "activation statistics differ")
    print(f"Verified {checked} checksums and replayed {attempts:,} generations on {len(keys)} questions.")
    print("Reproduced paired statistics, voting cost and 64-pair activation diagnostics.")


if __name__ == "__main__":
    main()
