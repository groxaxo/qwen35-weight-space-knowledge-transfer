"""Inspect and intervene on the frozen Qwen4 routed feed-forward output."""

import os
from pathlib import Path

import numpy as np
import torch
from vllm import LLM, SamplingParams

MODEL = os.environ.get("QWEN4_TEACHER_DIR", "Qwen/Qwen4-35B-A3B-FP8")


def build_teacher(max_num_seqs=1):
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Qwen4 teacher probe requires two visible GPUs")
    tensor_parallel = int(os.environ.get("QWEN4_MRI_TP", "1"))
    if tensor_parallel not in (1, 2):
        raise ValueError("Expected one or two tensor-parallel workers")
    return LLM(
        model=MODEL, dtype="bfloat16", pipeline_parallel_size=2 // tensor_parallel,
        tensor_parallel_size=tensor_parallel,
        distributed_executor_backend="mp", enforce_eager=True, trust_remote_code=True, async_scheduling=False,
        language_model_only=True, worker_extension_cls="qwen4_hooks.CodingWorker",
        max_model_len=2048, max_num_batched_tokens=2048,
        max_num_seqs=max_num_seqs, gpu_memory_utilization=0.94, enable_prefix_caching=True,
        disable_custom_all_reduce=True, enable_flashinfer_autotune=False,
        engram_config={"cpu_offload": True, "disk_offload": False},
        attention_config={"indexer_kv_dtype": "bf16"},
    )


def prompt_ids(engine, prompt):
    return engine.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )


def read_activations(engine):
    result = {}
    for group in engine.collective_rpc("coding_hooks", args=("read",)):
        for layer, (shape, raw) in group.items():
            values = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            layer = int(layer)
            if layer in result and not np.array_equal(result[layer], values):
                raise RuntimeError(f"Tensor parallel replicas disagree at layer {layer}")
            result[layer] = values
    return result


def score_prefix(engine, ids):
    if not engine.reset_prefix_cache():
        raise RuntimeError("Could not reset teacher caches between intervention conditions")
    result = engine.generate(
        [{"prompt_token_ids": ids}],
        SamplingParams(temperature=0, max_tokens=1, logprobs=5),
        use_tqdm=False,
    )[0].outputs[0]
    return {token: score.logprob for token, score in result.logprobs[0].items()}


def main():
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, default=Path("runs/teacher_smoke.json"))
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    engine = build_teacher(max_num_seqs=8 if args.study else 1)
    local_layers = engine.collective_rpc("coding_hooks", args=("clear",))
    layers = tuple(sorted({layer for span in local_layers for layer in span}))
    assert layers == tuple(range(40)), local_layers
    ids = prompt_ids(engine, "Write a complete Python function named prefix_sums that returns the running sums of a list of integers.")
    warmup = score_prefix(engine, ids)
    baseline = score_prefix(engine, ids)
    baseline_again = score_prefix(engine, ids)
    # Capture all layers on one prefill and verify that observation changes no scores.
    registration = engine.collective_rpc("coding_hooks", args=("capture", layers))
    assert sorted({layer for group in registration for layer in group}) == list(layers)
    observed = score_prefix(engine, ids)
    activations = read_activations(engine)
    engine.collective_rpc("coding_hooks", args=("capture", layers))
    score_prefix(engine, ids)
    second_capture = read_activations(engine)
    shifts = {layer: float(np.max(np.abs(activations[layer] - second_capture[layer]))) for layer in layers}
    first_unstable = next((layer for layer, delta in shifts.items() if delta > 0.05), None)
    assert {i: values.shape for i, values in activations.items()} == {
        i: (len(ids), 2048) for i in layers
    }
    chosen_layer = 37
    channels = tuple(int(i) for i in abs(activations[chosen_layer][-1]).argsort()[-64:])
    engine.collective_rpc("coding_hooks", args=("suppress", (chosen_layer,), channels))
    changed = score_prefix(engine, ids)
    engine.collective_rpc("coding_hooks", args=("clear",))
    replay = score_prefix(engine, ids)
    def shift(left, right):
        shared = left.keys() & right.keys()
        if not shared:
            raise RuntimeError("Top-logprob outputs have no shared token")
        return max(abs(left[token] - right[token]) for token in shared)

    variation = max(shift(baseline, baseline_again), shift(baseline, observed), shift(baseline, replay))
    effect = shift(baseline, changed)
    top = lambda scores: max(scores, key=scores.get)
    same_top = all(top(baseline) == top(run) for run in (baseline_again, observed, replay))
    print({
        "warmup_top": top(warmup), "baseline_top": top(baseline), "baseline_again_top": top(baseline_again),
        "captured_top": top(observed), "replay_top": top(replay), "ablation_top": top(changed),
        "repeat_delta": shift(baseline, baseline_again), "capture_delta": shift(baseline, observed),
        "replay_delta": shift(baseline, replay), "intervention_delta": effect,
    }, flush=True)
    repeatable = same_top and variation <= 0.08
    changed_enough = top(baseline) != top(changed) or effect >= variation + 0.02
    record = {
        "complete": True, "passed": repeatable and changed_enough, "layers_captured": len(activations), "channels_per_layer": 2048,
        "tokens": len(ids), "unchanged_top_token_with_capture_and_replay": same_top,
        "maximum_baseline_logprob_variation": variation, "intervention_logprob_shift": effect,
        "intervention_exceeded_noise": changed_enough, "smoke_layer": chosen_layer,
        "first_layer_with_repeat_activation_drift": first_unstable,
        "per_layer_repeat_activation_max_absolute_delta": shifts,
        "seconds": round(time.monotonic() - started, 2),
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)
    if args.study:
        from teacher_study import main as study
        study(engine, smoke=record)
    elif not record["passed"]:
        raise RuntimeError("Teacher did not pass the repeated-prompt noise gate")


if __name__ == "__main__":
    main()
