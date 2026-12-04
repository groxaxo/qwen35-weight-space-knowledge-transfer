# Qwen4 activation transfer to Qwen3.5-9B

We tested whether causal interventions could identify coding-related channels in Qwen4-35B-A3B-FP8 and whether matching those activations improved a Qwen3.5-9B coding adapter. The teacher failed causal confirmation. The 40,000-task comparison found a **+0.1025 percentage-point** overall difference from adding activation supervision, with a paired 95% interval of **−0.030 to +0.235**. We selected the **64-channel answer-only adapter**. It solved **66 of 100** coding tasks in the width sweep, compared with **55 of 100** for frozen 9B, a paired difference of **+11 points** (95% interval **+2 to +20**).

The released artifact includes all **2,097,152 trained FP32 parameters** for the selected run. It attaches to a pinned upstream Qwen3.5-9B base through four nonlinear adapters. We also released the frozen experimental controls and aligned teacher tensors to support replay. [Hugging Face model and weights](https://huggingface.co/groxaxo/Qwen3.5-9B-Answer-Only-Coding-Adapter)

## Teacher localization

We measured 2,048 output channels in each of the 40 teacher MLP blocks, after combining the routed experts and gated shared expert. Using reference-answer prefixes at 24 aligned positions, we ranked groups on disjoint calibration and discovery sets. A 24-task screen chose between coding-activation and coding-versus-copy rankings. For the 64-task confirmation we replaced each selected channel with its calibration mean and applied the same intervention to variance-matched control channels. The free-form prompts requested complete Python functions or unmarked repairs. Functional tests scored greedy answers.

| Teacher confirmation arm | Passes |
| --- | ---: |
| Untouched | 41/64 |
| Untouched repeat | 45/64 |
| Selected channels replaced by their means | 43/64 |
| Matched control channels replaced by their means | 39/64 |

The two untouched runs agreed on 60 of 64 cases. The baseline-minus-intervention effect was −3.125 points (95% interval −12.5 to +4.69). The control-minus-intervention effect was −6.25 points (−17.19 to +4.69). The runtime repeatability check also failed. The gate required a repeatable runtime, a selected-channel suppression drop of at least five points, and lower confidence bounds above zero for both the drop and the difference from the matched control. We retained the activation targets for diagnostic comparisons. [Teacher verdicts](evidence/teacher_verdicts.json) · [Causal receipt](evidence/teacher_summary.json) · [Channel groups](evidence/teacher_groups.json)

## Student design

The original V5 preservation procedure supplied anchor examples and regression prompts. The 9B experiments started from the upstream BF16 Qwen3.5-9B text model. Four adapters operated on MLP blocks 15, 19, 20 and 29, mapped by relative depth from teacher blocks 19, 24, 25 and 37. Each adapter takes the normalized MLP input through two bias-free linear projections with tanh between them. The added output is limited to 8% of the native MLP output RMS at each token. The inference hook modifies the final position of each forward step. The adapter can be attached to a specific coding request and detached afterward.

All arms used the same 120 verified Python fit examples, 24 aligned answer positions per example, 132 AdamW updates at 0.00065 with 0.01 weight decay, a logical batch of two and gradient clipping at 1.0. They replayed sampled V5 examples with a KL loss weighted by 3. The MRI arm added a 0.65-weighted MSE loss on archived teacher activations. The shuffled arm moved the activation targets between examples of the same task kind. For the width sweep, the three widths used microbatches of one and the same training budget. The first 64 bottleneck coordinates carried the auxiliary loss at each width. [Original fit receipts](evidence/width_frozen.json) · [Fit code](fit.py)

### 250-task pilot

| Arm | Functional passes |
| --- | ---: |
| Frozen 9B | 190/250 |
| Answer-only | 205/250 |
| MRI | 207/250 |
| Shuffled activation targets | 207/250 |

The answer-only arm gained +6.0 points over frozen 9B (95% interval +2.0 to +10.4). The MRI arm gained +0.8 points over answer-only (−1.2 to +2.8) and tied the shuffled arm (−2.0 to +2.0). The pilot included 125 synthesis and 125 unmarked repair tasks. [Pilot verdicts](evidence/pilot_verdicts.json)

### 40,000-task comparison

This experiment replayed the two frozen pilot checkpoints. The width-sweep checkpoints were fitted later. Coding contained 5,000 synthesis and 5,000 unmarked repairs. The other categories used five generated families each and exact final-answer scoring.

| Category | Answer-only | MRI | MRI gain in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Coding | 7,854/10,000 | 7,861/10,000 | +0.07 | −0.36 to +0.50 |
| Logic | 5,082/10,000 | 5,114/10,000 | +0.32 | +0.08 to +0.57 |
| Math | 41/10,000 | 46/10,000 | +0.05 | −0.03 to +0.13 |
| Reasoning | 794/10,000 | 791/10,000 | −0.03 | −0.21 to +0.15 |
| **Overall** | **13,771/40,000** | **13,812/40,000** | **+0.1025** | **−0.030 to +0.235** |

There were 386 MRI-only passes and 345 answer-only passes. The overall interval uses a category-stratified paired bootstrap. The logic row is a small, secondary result. Exact-answer scores depend on the generated families, the response format, and decoding with thinking disabled. Many math and reasoning outputs failed this scoring setup. [Original final receipt](evidence/eval40000_final.json) · [Frozen cohort manifest](data/eval40000_manifest.json)

### Width sweep and checkpoint selection

The independent width evaluation contained 100 tasks per category. Each fit used 2.10M, 4.19M or 8.39M trainable parameters at width 64, 128 or 256. We used a separate 160-task diagnostic set to replay the pilot conditions before fitting.

| Arm | Coding /100 | Logic /100 | Math /100 | Reasoning /100 |
| --- | ---: | ---: | ---: | ---: |
| Frozen 9B | 55 | 48 | 1 | 9 |
| **64 answer-only** | **66** | **49** | **1** | **10** |
| 64 MRI | 67 | 49 | 1 | 8 |
| 64 shuffled | 67 | 48 | 1 | 9 |
| 128 answer-only | 65 | 48 | 0 | 9 |
| 128 MRI | 67 | 49 | 1 | 9 |
| 128 shuffled | 64 | 49 | 1 | 8 |
| 256 answer-only | 62 | 48 | 1 | 9 |
| 256 MRI | 61 | 49 | 1 | 9 |
| 256 shuffled | 65 | 48 | 1 | 9 |

The 64-channel answer-only arm gained 16 coding passes and lost five relative to frozen 9B. Several controls solved one additional coding task. The 64-channel answer-only arm has the simplest training objective, ties for the smallest tested width and had the highest total among the answer-only arms. We selected it after seeing the holdout, which makes its score a selection result. We used one fit per arm. The paired intervals quantify variation across tasks for these runs. The fresh splits are disjoint from this study's earlier splits under the source and overlap checks. Pretraining exposure is unknown. [Width sweep and pairwise comparisons](evidence/width_final.json) · [Selected fit receipt](evidence/width_w64_answer_only.fit.json)

With adapters detached, ordinary 9B matched all **84 archived responses** and generic-text perplexity **7.320608591174246** before and after evaluation. With the selected adapter enabled for the legacy stress replay, perplexity was **7.334265168330232**, with 47/54 factual-edit answers and 30/30 controls correct. The loader defaults to the detached route and uses an explicit coding switch. [Ordinary replay evidence](evidence/ordinary.json) · [Preservation code](preservation.py)

## Reproduce the release

Use Python 3.12 or later, a CUDA build of PyTorch, and the [Python requirements](requirements.txt). The original student ran on a single RTX 3090 with torch **2.13.0+cu130**, Transformers **5.5.3**, eager attention, BF16 base weights and FP32 adapter weights. The coding grader executes candidates only in disposable Docker containers with a pinned image, networking disabled, a read-only filesystem and an unprivileged user. Pull the image once before running coding evaluations.

```sh
python -m pip install -r requirements.txt
python verify.py
docker pull python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
python run_adapter.py --coding "Write a Python function to merge overlapping intervals."
python evaluate.py evaluation w64_answer_only width64.json
python evaluate.py evaluation frozen_9b frozen9b.json
python evaluate.py eval40000 answer_only pilot-answer-only-40000.json
python evaluate.py eval40000 mri pilot-mri-40000.json
python fit.py answer_only refit/w64_answer_only.safetensors --width 64 --microbatch 1
python preservation.py --stress
```

Run these commands from this directory in the cloned repository. The base can be downloaded automatically or supplied as a local directory with option "model". The released weights contain eight tensors. Their SHA-256 is "8332ea15e7ef1cdf2c8bda3d04722a1052a01d0888a87a8b2ab2758f7ca6496d". Use "verify.py --weights PATH" to check your download. The frozen checkpoints enable exact-weight replay and the fit script re-executes the original optimizer loop. Bitwise retraining identity across hardware and software builds has not been established.

The teacher hook and selection code can be replayed with two GPUs, the pinned Qwen4 checkpoint, and the Qwen4-capable vLLM build **0.1.dev26393+gf247de72b** used for the study. Set "QWEN4_TEACHER_DIR" and "QWEN35_STUDENT_DIR" to the pinned local snapshots. Set "QWEN4_MRI_TP=1", "VLLM_WORKER_MULTIPROC_METHOD=spawn" and "VLLM_DISABLE_SHARED_EXPERTS_STREAM=1", then run "python teacher_probe.py --study". The archived "donor.safetensors" and fit offsets let the student pipeline run independently of that teacher stack. [Teacher snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/7e689cc8aa1658cac9c3186dacd502852f312385) · [Student snapshot](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

The released source ports the original fit, hook, prompt, grading and evaluation routines to a standalone directory. Frozen split files preserve the exact benchmark inputs. The verifier checks them against their original manifests and recomputes the primary scores from per-task verdicts. A release replay on one RTX 3090 matched all 100 individual coding verdicts for the selected checkpoint. [Release replay receipt](evidence/release_replay.json) [Original source hashes](evidence/source_sha256.json) · [Original model-file hashes](evidence/provenance.json) · [Data and licensing](DATA_LICENSE.md)
