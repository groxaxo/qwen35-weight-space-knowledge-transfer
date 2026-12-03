# CCNT V6 — one-RTX-3090 coding-neuron transfer pilot

This is a separate experiment implementing a bounded pilot of PROPOSAL.md. Original V5 and the 1000-fact failure artifacts are unchanged. No new environments, full model downloads, or public repository mutations are needed.

## Reproduce from this public branch

The complete frozen input splits and measured evidence are included. Read [RESULTS.md](RESULTS.md) first: the V6 candidates failed the acceptance gates and must not replace V5.

Use a compatible CUDA-enabled environment with the recorded versions in requirements-tested.txt, one RTX 3090 (or compatible 24 GB GPU), and Docker. The included V5 reference directory contains its sparse patch, helper functions, preservation data, and integrity receipt. The original V5 training entrypoint is retained as a dependency; its unrelated historical training inputs are not bundled.

Fetch the exact original model revisions into v5_reference/models (or symlink your existing verified checkpoint directories there). The helper verifies all original shard hashes before use:

```bash
python prepare_models.py
```

The raw measured files are preserved in runs/. To avoid overwriting them, perform experiments in a separate copy of this directory. The following commands regenerate the pilot sequentially on one explicitly selected GPU:

```bash
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
python teacher_stage.py
python student_stage.py
python audit.py
python replay.py
python build_report.py
```

Use a free, authorized GPU. On a shared host, use its existing job scheduler instead of launching these commands concurrently. The Python grader uses the pinned Docker image recorded in protocol.json; it must be available locally. Generated code runs only in restricted CPU containers. The original run used torch 2.13.0+cu130, Transformers 5.5.3 and a single 3090; other environments may produce different numerical or generation results.

For the included evidence without downloading models:

```bash
python verify_public_evidence.py
CUDA_VISIBLE_DEVICES='' python -m unittest -v test_numerics
```

The frozen protocol and all input splits are ready to use. Dataset regeneration is optional and requires the separately sourced original seeds and previous-experiment exclusion evidence, supplied as CCNT_SEEDS_JSONL and CCNT_PRIOR_EXPERIMENT. The original dataset builder refuses to overwrite existing splits. See PUBLICATION_NOTES.md for exact release differences and omitted caches.

## Scope and departures from full proposal
- 200 candidate tasks, 16 independent causal probes, 24 selection tasks, 40 sealed test tasks. Prior specialist's 100 source task IDs and groups excluded, along with matching function names and high 4-gram overlap. Semantic/pretraining overlap is not ruled out.
- Teacher selected 64 units from each of blocks 11,19,27,31 using coding-vs-exact-copy contrast, not a gradient attribution screen. The group causal check uses matched control mean replacement, energy-matched low-selectivity controls and exact restoration.
- Student blocks 7,15,19,23. Actual patch budgets 128/256, not a 1024-2048-unit full scale-up. Earlier 54 V5 units explicitly protected.
- Fit biasless input and output ridge maps from paired token-aligned MLP captures; direct weight projection uses projected gate/up vectors and jointly fitted compensated down columns with normalized features, ridge floor and constrained iterations. Code-minus-copy teacher contribution provides bounded target. Shuffled output columns form the matched control.
- V5-style multi-layer full-network gradient refinement of selected existing triplets uses complete verified teacher answer token sequences, EOS, full-vocab baseline anchor KL and residual drift. Native sparse SFT starts with the same original student units; no teacher activations in that control. This compares direct initialization and native SFT, not a separate full LoRA/logit-distillation run. The previous LoRA trial is separate.
- The direct-weight functional gate is applied using temporary actual BF16 weights rather than a separate donor-activation injection at inference. Mapping fidelity is measured on held-out calibration sequences. Teacher causal gate applies to the full 256-unit donor group; 128-unit subset is not independently ablated in this pilot.
- V5 regression questions and generic PPL probes were exposed in earlier experiments and are reused, not new general capability tests. Additional 66 new-wording questions frozen before student evaluation; their source associations may have appeared in earlier studies. They do not prove broad preservation.
- A failed causal/projection gate blocks a claim of teacher neuron transfer, not diagnostic evaluation. Sealed outcomes cannot be used to choose candidates.
- Compare absolute code pass@1, paired regressions/recoveries and task-level bootstrap intervals; small pilot likely underpowered. No production promotion without gates. See runs/FINAL_REPORT.json and RESULTS.md for measured outcomes once complete.

## Evidence
protocol.json, supplemental_protocol.json, frozen task splits, source hashes, raw generated predictions and Docker test receipts, teacher profile/ablation/rescue records, alignment arrays and reports, BF16 compact patches, training losses, frozen candidate selection, final predictions, integrity audit. Large activation arrays remain local. See previous V5 project for original model and method provenance.
