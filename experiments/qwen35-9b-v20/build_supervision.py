"""Export matched final-only and verified-step supervision on the same questions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from verified_curriculum import verify

INSTRUCTION = ("Give the exact result on a final line beginning with Final answer:. "
               "If you use intermediate work, keep it above that line.")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def example(problem, solution, with_steps):
    answer = "Final answer: " + solution["answer"]
    content = (f"Steps: {json.dumps(solution['steps'], separators=(',', ':'))}\n{answer}"
               if with_steps else answer)
    return {"id": problem["id"], "family": problem["family"], "messages": [
        {"role": "user", "content": f"{problem['prompt']}\n\n{INSTRUCTION}"},
        {"role": "assistant", "content": content},
    ]}


def known_training(directory):
    file = directory / "train.jsonl"
    receipt = json.loads((directory / "manifest.json").read_text())["train"]
    data = rows(file)
    if sha256(file.read_bytes()).hexdigest() != receipt["sha256"] or len(data) != receipt["examples"]:
        raise ValueError("Training split differs from its frozen manifest")
    return {row["id"]: row for row in data}


def build(problems, candidates=None):
    selected = {}
    metrics = Counter()
    if candidates is not None:
        for entry in candidates:
            problem_id = entry["id"]
            if problem_id not in problems:
                raise ValueError(f"Candidate refers to a task outside the training split: {problem_id}")
            problem = problems[problem_id]
            solution = entry.get("solution")
            if not verify(problem["family"], problem["instance"], solution):
                metrics["rejected_bad_certificate"] += 1
                continue
            text = json.dumps(solution, sort_keys=True, separators=(",", ":"))
            if problem_id not in selected or (len(text), text) < (len(selected[problem_id]), selected[problem_id]):
                selected[problem_id] = text
            metrics["valid_candidates"] += 1

    arms = {"answer_only": [], "solver_steps": []}
    if candidates is not None:
        if not selected:
            raise ValueError("No verified teacher solutions. No matched comparison can be built.")
        arms["teacher_steps"] = []
    for problem_id, problem in problems.items():
        if candidates is not None and problem_id not in selected:
            continue
        gold = problem["solution"]
        arms["answer_only"].append(example(problem, gold, False))
        arms["solver_steps"].append(example(problem, gold, True))
        if candidates is not None:
            arms["teacher_steps"].append(example(problem, json.loads(selected[problem_id]), True))
    return arms, {**metrics, "matched_questions": len(arms["answer_only"])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("curriculum", type=Path)
    cli.add_argument("output", type=Path, help="New directory for matched training files")
    cli.add_argument("--teacher-candidates", type=Path, help="JSONL of task IDs and structured solutions")
    args = cli.parse_args()
    problems = known_training(args.curriculum)
    candidates = rows(args.teacher_candidates) if args.teacher_candidates else None
    arms, report = build(problems, candidates)
    args.output.mkdir()
    for name, records in arms.items():
        encoded = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode()
        (args.output / f"{name}.jsonl").write_bytes(encoded)
        report[name] = {"examples": len(records), "sha256": sha256(encoded).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
