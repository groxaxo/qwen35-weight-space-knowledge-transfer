"""Train one of the two V20 reasoning adapters on the frozen matched supervision."""
import argparse
import fcntl
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "supervision"
RELEASE = STUDY.parent / "qwen35-9b-adapter-study"
sys.path.insert(0, str(RELEASE))

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from adapter import LAYERS, RATIO, modify
from fit import V5_TRAINING, adapters_for, anchor_examples, code_logits, event, read, sha
from run_adapter import BASE_REVISION, chat, eos_id, load_student
from protocol import atomic_json, frozen_rows


def prepare(model, tokenizer, records):
    output = []
    for row in records:
        user, assistant = row["messages"]
        if user["role"] != "user" or assistant["role"] != "assistant":
            raise ValueError(f"Unexpected message roles in {row['id']}")
        prefix = chat(tokenizer, user["content"])
        target = tokenizer.encode(assistant["content"], add_special_tokens=False)
        target += [eos_id(model, tokenizer)]
        if len(prefix) + len(target) > 512:
            raise ValueError(f"Training example exceeds the planned token limit: {row['id']}")
        output.append((prefix, target))
    return output


def fit(arm, output, model_path, epochs, seed):
    rows = frozen_rows(DATA, arm)
    matched = frozen_rows(DATA, "solver_steps" if arm == "answer_only" else "answer_only")
    identity = lambda records: [(r["id"], r["family"], r["messages"][0]) for r in records]
    if identity(rows) != identity(matched):
        raise ValueError("Training arms must use identical problems, order and prompts")
    if len(rows) % 2:
        raise ValueError("An even cohort is required for two-example accumulation")
    if sha(V5_TRAINING) != "13c9ae8d5458adb1000cc66adbc069c4d3cb202967330741ce244ff7fc4bdf72":
        raise ValueError("Frozen preservation anchors changed")
    base_hashes = read(RELEASE / "evidence/provenance.json")["student"]["configuration_and_weight_index_sha256"]
    if any(sha(model_path / name) != value for name, value in base_hashes.items()):
        raise ValueError("Local base snapshot differs from the archived Qwen3.5-9B snapshot")

    steps = epochs * len(rows) // 2
    config = {
        "version": "v20", "arm": arm, "base_revision": BASE_REVISION, "layers": LAYERS,
        "width": 64, "residual_rms_limit": RATIO, "epochs": epochs, "seed": seed, "steps": steps,
        "learning_rate": 0.00065, "weight_decay": 0.01, "examples_per_update": 2,
        "anchor_kl_weight": 3.0, "data_sha256": sha(DATA / f"{arm}.jsonl"),
        "anchors_sha256": sha(V5_TRAINING), "examples_per_epoch": len(rows),
    }
    # Persist the job's immutable identity before any model work.
    atomic_json(output / "train_config.json", config, compare=True)
    receipt_path = output / "train_receipt.json"
    weights_path = output / f"v20_{arm}.safetensors"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if receipt["sha256"] != sha(weights_path):
            raise ValueError("Completed weight file differs from its training receipt")
        event("fit", "Existing V20 checkpoint verified", arm=arm, done=steps, total=steps)
        return

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model, tokenizer = load_student(model_path)
    train = prepare(model, tokenizer, rows)
    anchors = anchor_examples(model, tokenizer)
    adapters = adapters_for(model, dict.fromkeys(LAYERS, 64))
    optimizer = torch.optim.AdamW(adapters.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    rng = np.random.default_rng(seed)
    schedule = np.concatenate([rng.permutation(len(rows)) for _ in range(epochs)]).reshape(-1, 2)

    recovery_path = output / "optimizer_checkpoint.pt"
    done = 0
    history = []
    if recovery_path.exists():
        state = torch.load(recovery_path, map_location="cpu", weights_only=True)
        adapters.load_state_dict(state["adapter"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        done = state["step"]
        event("resume", "Resuming V20 fit", arm=arm, done=done, total=steps)

    device = next(model.parameters()).device
    starts = [torch.zeros(1, device=device, dtype=torch.long)]
    recent_ce, recent_anchor = [], []
    with modify(model, adapters, mode="all", starts=starts):
        for step in range(done, steps):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for index in schedule[step]:
                prefix, target = train[index]
                ids = torch.tensor([prefix + target[:-1]], device=device)
                positions = torch.arange(len(prefix) - 1, len(prefix) - 1 + len(target), device=device)[None]
                starts[0].fill_(len(prefix) - 1)
                logits = code_logits(model, ids, torch.ones_like(ids), positions)[0]
                ce = F.cross_entropy(logits, torch.tensor(target, device=device))
                (ce / 2).backward()
                losses.append(ce.detach())
                del logits, ce

            ids, mask, positions, reference = anchors[step % len(anchors)]
            starts[0].zero_()
            anchor = F.kl_div(F.log_softmax(code_logits(model, ids, mask, positions), dim=-1),
                              reference, reduction="batchmean", log_target=True) / positions.shape[-1]
            (config["anchor_kl_weight"] * anchor.clamp_min(0)).backward()
            norm = torch.nn.utils.clip_grad_norm_(adapters.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            recent_ce.append(float(torch.stack(losses).mean()))
            recent_anchor.append(float(anchor.detach()))
            complete = step + 1
            if complete == 1 or complete % 16 == 0 or complete == steps:
                stats = {"step": complete, "mean_ce": sum(recent_ce) / len(recent_ce),
                         "mean_anchor_kl": sum(recent_anchor) / len(recent_anchor),
                         "gradient_norm": float(norm)}
                history.append(stats)
                event("fit", "V20 training update", arm=arm, done=complete, total=steps, **stats)
                recent_ce.clear()
                recent_anchor.clear()

            if complete % 64 == 0 or complete == steps:
                temp = recovery_path.with_suffix(".tmp")
                torch.save({"step": complete, "adapter": adapters.state_dict(),
                            "optimizer": optimizer.state_dict(), "history": history}, temp)
                temp.replace(recovery_path)

    tensors = {key: value.detach().cpu().contiguous() for key, value in adapters.state_dict().items()}
    if not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError("Non-finite adapter tensors")
    temp = weights_path.with_suffix(".tmp")
    save_file(tensors, temp, metadata={"version": "v20", "arm": arm, "base_revision": BASE_REVISION})
    temp.replace(weights_path)
    atomic_json(receipt_path, {
        "sha256": sha(weights_path), "weights": weights_path.name, "updates": steps,
        "parameters": sum(value.numel() for value in tensors.values()),
        "supervised_tokens_per_epoch": sum(len(target) for _, target in train),
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0), "history": history,
    })
    event("frozen", "V20 trained checkpoint saved", arm=arm, done=steps, total=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("answer_only", "solver_steps"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4182026)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    out = args.run / args.arm
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.arm, out, args.model, args.epochs, args.seed)


if __name__ == "__main__":
    main()
