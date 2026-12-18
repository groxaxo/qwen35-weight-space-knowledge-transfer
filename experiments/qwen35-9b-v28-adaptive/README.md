# V28-A · Adaptive retry and consensus (18 December 2026)

Isolated follow-up to V28 at commit `0283737917ec43dfd3d21079dfe4af0bdb2cf498`. No weights, original files, service settings or production promotion are changed.

## What is being tested

All policies use frozen BF16 Qwen3.5-9B, same V28 prompt/format, seed derivation, temperature, top-p, no-thinking chat template, 2,048 output cap, stop-only parsing and earliest-valid tie break. Five policies:

- **single**: greedy only.
- **fixed3**: greedy + two seeded samples.
- **conditional3**: original `consensus.choose`, omitting the third draw when its vote is already determined.
- **retry_parseable**: stop at the first parseable result, up to three draws. No voting benefit after a parseable result.
- **adaptive**: accept the greedy answer only if the original strict parser agrees with the normalized answer, and it finished within a calibrated token-length threshold. Otherwise apply the original conditional-third rule. Short completion is a heuristic, not proof of correctness.

The exact third-draw guarantee applies to the same saved draw prefix only. Skipping draw two is probabilistic and can break a fixed vote. Independent live runs may produce different generations because dynamic batches differ.

## Registration

`registration.json` is frozen before fresh model inference. The 240 new instances (40 per V28 family, seed 28121801) are generated with unmodified V28 task generators and dual answer checks. No normalized ID overlap with the 440 archived questions or regenerated V28 development questions. This verifies exact overlap with those sets, not all possible training material; new instances share templates. The model process reads questions only; no answer key, external solver, or tools are passed to inference.

Calibrate on the old 240 fresh items only, separately for each prompt. Grid 0,128,256,512,768,1024,1536,2048 output tokens. Pick the highest savings subject to <=2 percentage point net accuracy loss and no family losing >2 answers vs fixed3. The thresholds are **512 standard** and **768 structured**. BBH is an untouched historical diagnostic for this selection (not a new panel).

Primary comparison: adaptive vs fixed3 on new structured tasks, with paired family-stratified bootstrap 20,000 replicates, 95% pointwise interval. Exploratory: all other policy/prompt comparisons and shared-draw replay of fixed3. Hypothetical success requires lower CI bound > -2 percentage points and >=10% generated-token reduction. The interval is not a multiple-comparison-adjusted claim; sample size may be inadequate to establish noninferiority. No automatic deployment.

## Historical CPU replay (not new inference)

| Prompt/panel | Single | Fixed3 | Conditional3 correct / savings | Adaptive correct / savings | Retry-only correct / savings |
|---|---:|---:|---:|---:|---:|
| Fresh standard (240) | 126 | 151 | 151 / 18.3% | 150 / 18.7% | 143 / 48.6% |
| Fresh structured (240) | 141 | 166 | 166 / 19.8% | 162 / 24.3% | 158 / 50.9% |
| BBH standard (200) | 172 | 175 | 175 / 21.5% | 175 / 40.9% | 174 / 48.7% |
| BBH structured (200) | 173 | 175 | 175 / 27.0% | 174 / 50.3% | 173 / 57.5% |

Fresh structured adaptive skipped 31 second calls, saving 45,963 additional generated tokens vs conditional3, while losing four net correct answers. Retry-only skipped 185 second calls and recovered 17 correct answers vs single, but lost eight net vs fixed3. BBH is easier and may overlap pretraining; do not generalize the savings to novel work. All values in this table are replayed, not measured wall-clock/power. See `historical_replay.json` for paired effects, input tokens, per-family scores and actual attempt counts.

## Run from this directory

Python 3.12, no GPU/dependencies required for CPU tests or preparation:

```bash
python -B -m unittest -v test_adaptive
python -B study.py prepare --out ./fresh-run
cmp registration.json fresh-run/registration.json
```

The prepared questions and separate key remain local; the registration includes both file hashes. Use a new path; preparation refuses overwrites. To run a real benchmark, download the exact model snapshot and use the original vLLM/PyTorch runtime:

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir /path/to/v28-model
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
# Run in an exclusive one-GPU GPUQ slot or equivalent; CUDA_VISIBLE_DEVICES maps physical GPU.
python -B -u benchmark.py --model /path/to/v28-model --run fresh-run --out live --style structured --policies fixed3 adaptive conditional3 single retry_parseable
python -B -u benchmark.py --model /path/to/v28-model --run fresh-run --out live --style standard --policies adaptive fixed3 single conditional3 retry_parseable
python -B study.py score --run fresh-run --outputs live --report live-report.json
```

Each invocation verifies all original BF16 model hashes and runtime versions (vLLM 0.1.dev26393+gf247de72b, torch 2.14.0+cu132, transformers 5.24.1, NumPy 2.3.5). Original engine settings are reused except for the adapter worker extension, which is unnecessary for native frozen inference. Warm-up smoke question excluded from timing. Every live policy invokes only its selected attempts, not all three then pretending to save time. No service API or changes to power limits. Output dirs refuse overwriting; rerun partial arms in a separate output directory or preserve their failed records before retrying.

## Measurement interpretation

- Shared-draw replay from the held-out fixed3 outputs yields controlled accuracy, input/output token and attempts comparisons; no replay timing/power claims.
- Independent live arms record complete batch latency, p50/p95 batch latency, wall time, questions/sec, generated tokens/sec, input and output totals. Base batches identical within prompt; later rounds only include selected rows. `--batch-size 1` measures per-question latency; default 48 reports **batch** latency, not TTFT or individual latency. Sequential rounds are used for fixed voting as well.
- NVIDIA-SMI board telemetry, sampled approximately every 0.5s, reports peak allocated/used board VRAM, time-weighted power, peak power and estimated board energy (sampled trapezoid). Missing telemetry is null. GPU memory reservation may remain essentially constant across policies. Board metrics are not whole-system energy; batches and system load can change them.
- Full raw generations and per-batch stage timing retained locally. Only completed arms are scored; any incomplete arm cannot pass primary gate. Score validates key/question registration hashes, completeness and route decisions. Paired bootstrap assumes these six families fixed; task variants are not independent evidence of broader model capabilities.
