"""Exercise the existing coding and ordinary routes after attaching and detaching V20."""
import argparse
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
RELEASE = STUDY.parent / "qwen35-9b-adapter-study"
sys.path.insert(0, str(RELEASE))

import torch
from adapter import modify
from evaluate import evaluate as coding_score, read_cohort
from fit import read
from preservation import evaluate, perplexity
from protocol import atomic_json
from run_adapter import WEIGHTS_SHA256, chat, generate_batch, load_adapter, load_student, published_weights


def replay(model, tok, run):
    arm = run / "solver_steps"
    trained = read(arm / "train_receipt.json")
    v20 = load_adapter(arm / trained["weights"], "cuda:0", trained["sha256"])

    with modify(model, v20):
        generate_batch(model, tok, [chat(tok, "What is 1/6 plus 1/3? Give the exact result.")], max_new_tokens=32)
    frozen = read(RELEASE / "evidence/ordinary.json")["pilot"]
    questions = read(RELEASE.parent / "v5/evidence/sealed_test.json")["cases"]
    text = RELEASE.parents[1] / "data/sealed/generic_test.jsonl"
    ordinary = evaluate(model, tok, questions, "detached_after_v20")
    ppl = perplexity(model, tok, text)["ppl"]
    old_coding = read(RELEASE / "evidence/width_evaluated_verdicts.json")["w64_answer_only"]
    old_coding = [row for row in old_coding if row["category"] == "coding"]
    coding = load_adapter(published_weights(), "cuda:0", WEIGHTS_SHA256)
    rows = [row for row in read_cohort("evaluation") if row["category"] == "coding"]
    actual = coding_score(model, tok, rows, len(rows), coding)

    receipt = {
        "ordinary": {"exact_responses": sum(a == b for a, b in zip(ordinary["predictions"], frozen["predictions"], strict=True)),
                     "cases": len(questions), "perplexity": ppl, "archived_perplexity": frozen["ppl"]},
        "coding": {"exact_verdicts": sum(a == b for a, b in zip(actual, old_coding, strict=True)),
                   "cases": len(rows), "passed": sum(row["passed"] for row in actual),
                   "archived_passed": sum(row["passed"] for row in old_coding)},
    }
    atomic_json(run / "preservation.json", receipt)
    print(receipt, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(4)
    model, tok = load_student(args.model)
    replay(model, tok, args.run)


if __name__ == "__main__":
    main()
