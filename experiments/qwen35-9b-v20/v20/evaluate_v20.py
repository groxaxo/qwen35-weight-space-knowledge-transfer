"""Evaluate V20, its matched control, and frozen 9B on the reasoning curriculum."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import re
import sys

STUDY = Path(__file__).resolve().parents[1]
REASONING = STUDY
RELEASE = STUDY.parent / "qwen35-9b-adapter-study"
sys.path[:0] = [str(RELEASE), str(REASONING)]

import torch

from adapter import modify
from build_supervision import INSTRUCTION
from exact_grade import normalize
from fit import event, read, sha
from protocol import atomic_json, frozen_rows
from run_adapter import BASE_REVISION, chat, load_adapter, load_student, pad
from verified_curriculum import number, verify

BATCH = 16
LIMIT = 384
BASE = "frozen_9b"
ARMS = ("answer_only", "solver_steps")
SPLITS = ("development", "holdout", "structural_holdout")
PROMPTS = {
    "matched": INSTRUCTION,
    "compact": "Work through the calculation in a few short steps. Put only the exact result after Final answer: on the last line.",
}
FINAL = re.compile(r"^(?:final\s+)?answer\s*:\s*(.+)$", re.I)


def verdict(row, text, hit_cap, generated):
    lines = [line.strip() for line in text.strip().splitlines()
             if line.strip() and line.strip().lower() not in {"\x60\x60\x60", "\x60\x60\x60json"}]
    last = lines[-1].replace("**", "").strip() if lines else ""
    marker = FINAL.fullmatch(last)
    raw_answer = marker[1].strip() if marker else (last if not hit_cap else "")
    answer = normalize(raw_answer, "number")
    valid_steps = False
    has_steps = False
    for line in lines[:-1]:
        if not line.lower().startswith("steps:"):
            continue
        has_steps = True
        if answer is not None:
            try:
                steps = json.loads(line.split(":", 1)[1])
                valid_steps = verify(row["family"], row["instance"],
                                     {"steps": steps, "answer": str(answer)})
            except (TypeError, ValueError):
                valid_steps = False
        break
    return {
        "id": row["id"], "family": row["family"], "category": row["category"],
        "correct": answer == number(row["solution"]["answer"]), "parsed": answer is not None,
        "has_steps": has_steps, "valid_steps": valid_steps, "hit_cap": hit_cap,
        "generated_tokens": generated, "output": text,
    }


def generate(model, tok, prompts, device):
    inputs, mask, _ = pad(prompts, tok, device)
    with torch.inference_mode():
        result = model.generate(
            input_ids=inputs, attention_mask=mask, max_new_tokens=LIMIT, do_sample=False,
            use_cache=True, num_beams=1, logits_to_keep=1,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )[:, inputs.shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    outputs = []
    for tokens in result:
        length = next((i for i, token in enumerate(tokens) if token in eos), len(tokens))
        text = tok.decode(tokens[:length], skip_special_tokens=True)
        outputs.append((text, length >= LIMIT, length))
    return outputs


def score(model, tok, state, run, arm, split, mode, fingerprint):
    folder = REASONING / "curriculum"
    prompts = PROMPTS[mode]
    rows = frozen_rows(folder, split)
    signature = {"arm": arm, "prompt": mode, "instruction": prompts, "token_limit": LIMIT,
                 "batch_size": BATCH, "split_sha256": sha(folder / f"{split}.jsonl"),
                 "weights_sha256": fingerprint, "base_revision": BASE_REVISION}
    filename = run / arm / f"{split}_{mode}.json"
    partial = filename.with_suffix(".progress")
    if filename.exists():
        result = read(filename)
        if result["inputs"] != signature or [r["id"] for r in result["predictions"]] != [r["id"] for r in rows]:
            raise ValueError(f"Saved report does not match the current run: {filename}")
        return result

    cache = {}
    if partial.exists():
        prior = read(partial)
        if prior["inputs"] != signature:
            raise ValueError(f"Partial report does not match the current run: {partial}")
        cache = {r["id"]: r for r in prior["predictions"]}
    encoded = {row["id"]: chat(tok, row["prompt"] + "\n\n" + prompts) for row in rows}
    order = sorted(rows, key=lambda row: len(encoded[row["id"]]))
    device = next(model.parameters()).device
    with modify(model, state) if state is not None else nullcontext():
        for start in range(0, len(rows), BATCH):
            batch = order[start:start + BATCH]
            if all(row["id"] in cache for row in batch):
                continue
            values = generate(model, tok, [encoded[row["id"]] for row in batch], device)
            for row, output in zip(batch, values, strict=True):
                cache[row["id"]] = verdict(row, *output)
            atomic_json(partial, {"inputs": signature, "predictions": list(cache.values())})
            event("evaluate", "V20 reasoning evaluation", arm=arm, split=split, prompt=mode,
                  done=len(cache), total=len(rows))
    predictions = [cache[row["id"]] for row in rows]
    result = {"inputs": signature, "correct": sum(row["correct"] for row in predictions),
              "parsed": sum(row["parsed"] for row in predictions), "total": len(rows),
              "predictions": predictions}
    atomic_json(filename, result)
    partial.unlink(missing_ok=True)
    event("evaluated", "V20 evaluation split complete", arm=arm, split=split, prompt=mode,
          correct=result["correct"], parsed=result["parsed"], total=len(rows))
    return result


def train_receipt(run, arm):
    path = run / arm / "train_receipt.json"
    receipt = read(path)
    weight = path.parent / receipt["weights"]
    if sha(weight) != receipt["sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for {arm}")
    return weight, receipt["sha256"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="+", choices=(BASE, *ARMS))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--replay-routes", action="store_true")
    args = p.parse_args()
    checks = {arm: train_receipt(args.run, arm) for arm in ARMS}
    torch.set_num_threads(4)
    model, tok = load_student(args.model)

    for arm in args.arms:
        (args.run / arm).mkdir(parents=True, exist_ok=True)
    mode_path = args.run / "evaluation_config.json"
    if not mode_path.exists():
        if BASE not in args.arms:
            p.error("Frozen 9B must select the shared development prompt first")
        devs = {mode: score(model, tok, None, args.run, BASE, "development", mode, None)
                for mode in ("compact", "matched")}
        choice = max(devs, key=lambda mode: (devs[mode]["correct"], devs[mode]["parsed"]))
        atomic_json(mode_path, {"prompt": choice, "selection": "frozen 9B development only",
                                "development": {mode: result["correct"] for mode, result in devs.items()},
                                "token_limit": LIMIT, "batch_size": BATCH})

    mode = read(mode_path)["prompt"]
    cache = {BASE: (None, None)}
    for arm in set(args.arms) - {BASE}:
        weight, fingerprint = checks[arm]
        cache[arm] = (load_adapter(weight, "cuda:0", fingerprint), fingerprint)
    selected_splits = (args.split,) if args.split else (("development",) if args.development_only else SPLITS)
    for split in selected_splits:
        for arm in args.arms:
            with (args.run / arm / "eval.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                state, fingerprint = cache[arm]
                score(model, tok, state, args.run, arm, split, mode, fingerprint)

    if args.replay_routes and not (args.run / "preservation.json").exists():
        from replay_routes import replay

        replay(model, tok, args.run)


if __name__ == "__main__":
    main()
