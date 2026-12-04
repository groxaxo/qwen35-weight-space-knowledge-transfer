"""Run the trained V20 reasoning adapter on an explicit reasoning request."""
import argparse
from pathlib import Path
import sys

import torch

STUDY = Path(__file__).resolve().parents[1]
RELEASE = STUDY.parent / "qwen35-9b-adapter-study"
sys.path.insert(0, str(RELEASE))

from adapter import modify
from evaluate_v20 import PROMPTS, train_receipt
from fit import read
from run_adapter import chat, generate_batch, load_adapter, load_student


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question")
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "run")
    cli.add_argument("--max-new-tokens", type=int, default=384)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    weight, digest = train_receipt(args.run, "solver_steps")
    config = args.run / "evaluation_config.json"
    style = read(config)["prompt"] if config.exists() else "matched"
    torch.set_num_threads(4)
    model, tokenizer = load_student(args.model, args.device)
    state = load_adapter(weight, args.device, digest)
    prompt = chat(tokenizer, args.question + "\n\n" + PROMPTS[style])
    with modify(model, state):
        print(generate_batch(model, tokenizer, [prompt], args.max_new_tokens)[0])


if __name__ == "__main__":
    main()
