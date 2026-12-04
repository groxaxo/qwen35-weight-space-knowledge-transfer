"""Rank and confirm Qwen4 feed-forward coordinates, then export frozen targets."""

import hashlib
import json
import os
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer
from vllm import SamplingParams

from teacher_probe import build_teacher, prompt_ids, read_activations

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("QWEN4_STUDY_OUTPUT", str(HERE / "teacher_replay")))
STUDENT = os.environ.get("QWEN35_STUDENT_DIR", "Qwen/Qwen3.5-9B")
GRADER = sys.executable
LAYERS = tuple(range(40))
TOKENS = 24
WIDTH = 2048
CHANNELS = 64
SEED = 64192026


def put(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def emit(stage, message, **fields):
    line = json.dumps({"time": time.time(), "stage": stage, "message": message, **fields})
    fd = os.open(RUN / "events.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)
    print(line, flush=True)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split(name):
    data = HERE / "data"
    record = json.loads((data / "manifest.json").read_text())["splits"][name]
    path = data / f"{name}.json"
    assert checksum(path) == record["sha256"]
    rows = json.loads(path.read_text())
    assert len({row["id"] for row in rows}) == record["count"] == len(rows)
    return rows


def requested_positions(endpoints):
    if not endpoints:
        raise ValueError("Could not find an aligned answer prefix")
    picked = np.linspace(0, len(endpoints) - 1, TOKENS).astype(int)
    return [endpoints[i] for i in picked]


def answer_text(row):
    return "```python\n" + row["reference"].strip() + "\n```"


def alignment(tok, student_tok, target):
    ids = tok.encode(target, add_special_tokens=False)
    if student_tok is None:
        pairs = requested_positions(list(range(len(ids))))
        return ids, pairs, None
    student = student_tok(target, add_special_tokens=False, return_offsets_mapping=True)
    student_ends = {0, *(end for _, end in student["offset_mapping"])}
    matches = [(0, 0)]
    for consumed in range(1, len(ids)):
        decoded = tok.decode(ids[:consumed], skip_special_tokens=False)
        if len(decoded) in student_ends and target.startswith(decoded):
            matches.append((consumed, len(decoded)))
    chosen = requested_positions(matches)
    return ids, [position for position, _ in chosen], [offset for _, offset in chosen]


def captured(engine, prompt, ids, positions, groups=None):
    layer_ids = LAYERS if groups is None else tuple(groups)
    q = prompt_ids(engine, prompt)
    positions = [index + len(q) - 1 for index in positions]
    assert 0 <= min(positions) <= max(positions) < len(q) + len(ids) <= 2048
    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not clear cached teacher states before capture")
    engine.collective_rpc("coding_hooks", args=("capture", layer_ids, groups or (), positions))
    engine.generate(
        [{"prompt_token_ids": q + ids}],
        SamplingParams(temperature=0, max_tokens=1), use_tqdm=False,
    )
    values = read_activations(engine)
    assert set(values) == set(layer_ids)
    return np.stack([values[i] for i in layer_ids])


def scan(engine):
    tok = engine.get_tokenizer()
    moment = np.zeros((len(LAYERS), WIDTH), dtype=np.float64)
    square = np.zeros_like(moment)
    calibration = split("calibrate")
    for index, row in enumerate(calibration, 1):
        ids, positions, _ = alignment(tok, None, answer_text(row))
        values = captured(engine, row["prompt"], ids, positions)
        moment += values.mean(axis=1, dtype=np.float64)
        square += np.square(values, dtype=np.float64).mean(axis=1)
        if index % 12 == 0:
            emit("calibrate", f"Calibrated {index}/{len(calibration)}", done=index, total=len(calibration))
    center = (moment / len(calibration)).astype(np.float32)
    variance = square / len(calibration) - np.square(center, dtype=np.float64)
    scale = np.sqrt(np.maximum(variance, 1e-7)).astype(np.float32)
    coding = np.zeros_like(center)
    contrast = np.zeros_like(center)
    discovery = split("discovery")
    for index, row in enumerate(discovery, 1):
        answer = answer_text(row)
        ids, positions, _ = alignment(tok, None, answer)
        task = captured(engine, row["prompt"], ids, positions)
        copy = captured(engine, "Copy this Python program exactly:\n\n" + answer, ids, positions)
        coding += ((task - center[:, None]) / scale[:, None]).mean(axis=1)
        contrast += ((task - copy) / scale[:, None]).mean(axis=1)
        if index % 8 == 0:
            emit("discovery", f"Measured paired coding and copy traces {index}/{len(discovery)}", done=index, total=len(discovery))
    return center, scale, {"coding": abs(coding), "contrast": abs(contrast)}


def candidates(scores, scale):
    selected = [np.argsort(-values, kind="stable")[:CHANNELS] for values in scores]
    ordered = sorted(LAYERS, key=lambda layer: -float(scores[layer, selected[layer]].mean()))
    chosen = {}
    student_layers = set()
    for layer in ordered:
        student = layer * 32 // 40
        if student in student_layers:
            continue
        student_layers.add(student)
        chosen[layer] = [int(index) for index in selected[layer]]
        if len(chosen) == 4:
            break

    controls = {}
    for layer, indices in chosen.items():
        widths = scale[layer]
        available = np.ones(WIDTH, dtype=bool)
        available[indices] = False
        matched = []
        for original in sorted(indices, key=lambda index: -widths[index]):
            distances = np.where(available, abs(np.log(widths / widths[original])), np.inf)
            index = int(distances.argmin())
            matched.append(index)
            available[index] = False
        controls[layer] = matched
    return chosen, controls


def judge(rows, outputs):
    result = subprocess.run(
        [GRADER, str(HERE / "grade_outputs.py")],
        input=json.dumps({"rows": rows, "outputs": outputs}),
        encoding="utf-8", capture_output=True, timeout=900,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2500:])
    return json.loads(result.stdout)


def score(engine, name, rows, center, groups=None):
    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not clear teacher states before changing intervention")
    if groups is not None:
        means = {layer: center[layer, channels].tolist() for layer, channels in groups.items()}
        engine.collective_rpc("coding_hooks", args=("suppress", tuple(groups), groups, (), means))
    else:
        engine.collective_rpc("coding_hooks", args=("clear",))
    params = SamplingParams(temperature=0, max_tokens=320)
    verdicts = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        prompts = [{"prompt_token_ids": prompt_ids(engine, row["prompt"])} for row in batch]
        results = engine.generate(prompts, params, use_tqdm=False)
        verdicts += judge(batch, [result.outputs[0].text for result in results])
        emit("teacher_score", f"{name}: {len(verdicts)}/{len(rows)} graded", arm=name,
             done=len(verdicts), total=len(rows), passed=sum(row["passed"] for row in verdicts))
    engine.collective_rpc("coding_hooks", args=("clear",))
    put(RUN / f"{name}.json", {"predictions": verdicts, "total": len(rows),
                               "passed": sum(row["passed"] for row in verdicts)})
    return verdicts


def paired(a, b):
    if [row["id"] for row in a] != [row["id"] for row in b]:
        raise ValueError("Incompatible case order")
    differences = np.array([int(x["passed"]) - int(y["passed"]) for x, y in zip(a, b, strict=True)])
    draws = np.random.default_rng(SEED).choice(differences, size=(16000, len(differences))).mean(axis=1)
    return {"delta": float(differences.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main(engine=None, smoke=None):
    RUN.mkdir(exist_ok=True)
    if engine is None:
        engine = build_teacher(max_num_seqs=8)
    emit("teacher", "Teacher loaded; starting the activation study", runtime_smoke_passed=bool(smoke and smoke["passed"]))
    center, scale, rankings = scan(engine)
    groups = {name: candidates(scores, scale) for name, scores in rankings.items()}
    screen = split("screen")
    screen_base = score(engine, "screen_base", screen, center)
    effects = {
        name: paired(screen_base, score(engine, f"screen_{name}", screen, center, pair[0]))
        for name, pair in groups.items()
    }
    winner = max(("contrast", "coding"), key=lambda name: effects[name]["delta"])
    selected, matched = groups[winner]
    put(RUN / "teacher_groups.json", {"winner": winner, "screen": effects, "selected": selected, "matched": matched})
    confirm = split("confirm")
    base = score(engine, "confirm_base", confirm, center)
    ablated = score(engine, "confirm_selected", confirm, center, selected)
    control = score(engine, "confirm_matched", confirm, center, matched)
    replay = score(engine, "confirm_base_replay", confirm, center)
    loss, gap = paired(base, ablated), paired(control, ablated)
    repeat_agreement = sum(left["passed"] == right["passed"] for left, right in zip(base, replay, strict=True))
    repeat_gap = paired(base, replay)
    runtime_qualified = bool(smoke and smoke["passed"])
    qualified = runtime_qualified and loss["delta"] >= 0.05 and loss["ci95"][0] > 0 and gap["ci95"][0] > 0
    emit("confirm", "Qwen4 causal confirmation completed", qualified=qualified, loss=loss, matched_gap=gap)
    tok = engine.get_tokenizer()
    student_tok = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True, trust_remote_code=False)
    values = {}
    offsets = {}
    for i, row in enumerate(split("fit"), 1):
        ids, positions, offsets[row["id"]] = alignment(tok, student_tok, answer_text(row))
        donor = captured(engine, row["prompt"], ids, positions, selected)
        for layer, samples in zip(selected, donor, strict=True):
            chosen = selected[layer]
            z = (samples - center[layer, chosen]) / (2 * scale[layer, chosen])
            values.setdefault(str(layer * 32 // 40), []).append(np.clip(z, -0.95, 0.95))
        if i % 20 == 0:
            emit("teacher_targets", f"Cached {i}/120 aligned trajectories", done=i, total=120)
    donor_path = RUN / "donor.safetensors"
    save_file({layer: torch.from_numpy(np.stack(rows)).half() for layer, rows in values.items()}, donor_path)
    offset_path = RUN / "fit_offsets.json"
    put(offset_path, offsets)
    put(RUN / "teacher_summary.json", {
        "complete": True, "qualified": bool(qualified), "winner": winner,
        "runtime_qualified": runtime_qualified, "baseline_repeat_agreement": repeat_agreement,
        "baseline_repeat_total": len(base), "baseline_repeat_gap": repeat_gap,
        "base_drop": loss, "matched_gap": gap, "donor_sha256": checksum(donor_path),
        "offsets_sha256": checksum(offset_path), "groups_sha256": checksum(RUN / "teacher_groups.json"),
        "observed_coordinates": len(LAYERS) * WIDTH, "representation": "combined routed and gated shared MLP output",
    })
    # The sealed set is opened by the final scoring jobs after the student is frozen.


if __name__ == "__main__":
    main()
