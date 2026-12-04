"""Replay an experiment cohort using frozen weights and the original scoring policy."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gzip
import hashlib
import json
from pathlib import Path

import torch

from adapter import SEED, modify
from exact_grade import grade as grade_exact
from grade_outputs import grade_one
from run_adapter import REPO_ID, WEIGHTS, WEIGHTS_SHA256, chat, generate_batch, load_adapter, load_student

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("coding", "logic", "math", "reasoning")


def read_cohort(name):
    data = ROOT / "data"
    if name == "eval40000":
        raw = gzip.decompress((data / "eval40000.json.gz").read_bytes())
        expected = json.loads((data / "eval40000_manifest.json").read_text())["sha256"]
    elif name == "pilot":
        raw = (data / "sealed.json").read_bytes()
        expected = json.loads((data / "manifest.json").read_text())["splits"]["sealed"]["sha256"]
    else:
        raw = (data / f"width_{name}.json").read_bytes()
        expected = json.loads((data / "width_manifest.json").read_text())["splits"][name]["sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen cohort hash mismatch for {name}")
    return json.loads(raw)


def published_arm(name, cohort):
    from huggingface_hub import hf_hub_download

    if name == "w64_answer_only":
        return Path(hf_hub_download(REPO_ID, WEIGHTS)), WEIGHTS_SHA256
    if name in ("answer_only", "mri", "shuffled"):
        receipt = json.loads((ROOT / "evidence/student_frozen.json").read_text())["arms"][name]
        file = f"reproduction/pilot/{name}.safetensors"
    else:
        if cohort != "evaluation":
            raise ValueError("The 128/256 and retrained 64-channel arms use the evaluation cohort")
        receipt = json.loads((ROOT / "evidence/width_frozen.json").read_text())[name]
        file = f"reproduction/width/{name}.safetensors"
    return Path(hf_hub_download(REPO_ID, file)), receipt["sha256"]


def evaluate(model, tok, rows, block_size, adapter):
    encoded = [chat(tok, row["prompt"]) for row in rows]
    # Python's stable sort preserves the sealed order for equal token counts.
    order = sorted(range(len(rows)), key=lambda index: len(encoded[index]))
    results = {}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for start in range(0, len(order), block_size):
            block = order[start:start + block_size]
            pending = {}
            scope = modify(model, adapter) if adapter is not None else nullcontext()
            with scope:
                for offset in range(0, len(block), 16):
                    batch = block[offset:offset + 16]
                    answers = generate_batch(model, tok, [encoded[index] for index in batch])
                    for index, answer in zip(batch, answers, strict=True):
                        row = rows[index]
                        scorer = grade_one if row.get("category", "coding") == "coding" else grade_exact
                        pending[index] = pool.submit(scorer, (row, answer))
                    if len(pending) >= 48:
                        for index, future in pending.items():
                            results[index] = future.result()["passed"]
                        pending.clear()
            for index, future in pending.items():
                results[index] = future.result()["passed"]
            print(f"{len(results)}/{len(rows)} scored", flush=True)
    return [{"id": row["id"], "kind": row["kind"], "category": row.get("category", "coding"),
             "passed": results[index]} for index, row in enumerate(rows)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=["pilot", "diagnosis", "evaluation", "eval40000"])
    cli.add_argument("arm", help="frozen_9b, an archived pilot arm, or a width-sweep arm")
    cli.add_argument("output", type=Path)
    cli.add_argument("--weights", type=Path, help="Evaluate your own fitted weights")
    cli.add_argument("--model", help="Local directory for the pinned base snapshot")
    cli.add_argument("--category", choices=CATEGORIES, help="Evaluate only one category")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("choose a new output path")
    if args.cohort == "eval40000" and args.arm not in ("answer_only", "mri") and not args.weights:
        cli.error("use a pilot arm to replay the reported 40,000-task comparison")
    rows = read_cohort(args.cohort)
    active = [name for name in CATEGORIES if not args.category or name == args.category]
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model, tok = load_student(args.model)
    adapter = None
    if args.weights:
        adapter = load_adapter(args.weights, "cuda:0")
    elif args.arm != "frozen_9b":
        path, sha256 = published_arm(args.arm, args.cohort)
        adapter = load_adapter(path, "cuda:0", sha256)
    by_id = {}
    for category in active:
        selected = [row for row in rows if row.get("category", "coding") == category]
        block_size = 512 if args.cohort == "eval40000" else len(selected)
        if selected:
            by_id.update((row["id"], row) for row in evaluate(model, tok, selected, block_size, adapter))
    predictions = [by_id[row["id"]] for row in rows if row["id"] in by_id]
    totals = Counter(row["category"] for row in predictions)
    passes = Counter(row["category"] for row in predictions if row["passed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"arm": args.arm, "totals": totals, "passes": passes, "predictions": predictions},
                  stream, indent=2)
        stream.write("\n")
    print({category: f"{passes[category]}/{n}" for category, n in totals.items()})


if __name__ == "__main__":
    main()
