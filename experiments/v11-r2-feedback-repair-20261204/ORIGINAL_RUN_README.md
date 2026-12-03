# V11-r2 — feedback-conditioned repair and gated transfer

This rerun fixes the V11 repair harness and tests the amended teacher-to-student intervention. It is an exposed-development diagnostic, not an independent benchmark or a promoted model.

## Changes

- Real receipts for three predeclared visible tests precede the proposed implementation; seven remaining tests score generated code without entering feedback.
- Syntax/policy failures remain in the cohort. Hidden-only failures cannot select a task. Three invalid task/scorer contracts are excluded after static review; 17 eligible cases remain from 37 compatible development tasks.
- Concise Python implementation output, 512 new tokens, greedy decoding and fixed batches of four in every arm.
- Same faulty implementation in both calibration prompts. Correct reference code is teacher-forced only as a calibration target and is absent from the input prompts.
- Calibration reference docstrings/comments removed via AST transformation, with resulting programs rechecked in the existing CPU-only Docker sandbox.
- Compare original student, V5 without feedback, V5 with feedback, V5 resynthesis without the faulty-code anchor, and the teacher. Test mapped activation against native, random and shuffled controls.
- No permanent weight write unless the causal, executable, alignment and preservation gates all pass. No promotion from these reused development tasks. The V11 sealed task file is not read.

## Inputs and environment

Existing environment: `/home/op/miniforge3/envs/ai-toolkit/bin/python`.
Existing source models and V5 patch: `/home/op/Projects/qwen35-transfer-v5-3090-20261203`.
V11 parent: `/home/op/Projects/qwen35-transfer-v11-20261204`.
V12 is a separate experiment and is not modified.
Dataset: NVIDIA/OpenCodeInstruct, revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, CC-BY-4.0, reused local task pool. Original task specifications can contain examples semantically related to held-back assertions; semantic independence is not established.

`protocol.json` is the complete pre-run policy. `parent_receipt.json` records immutable source-copy hashes. `runs/run_info.json` records actual GPU, input/code hashes and runtime version. `runs/preparation.json` records actual admitted calibration and repair counts. `runs/FINAL_REPORT.json` and `RESULTS.md` exist only after completion.

## Validation

Thirty-three CPU checks cover deterministic visible/hidden separation, prompt leakage, syntax handling, safe json imports, output cardinality, Docker resource-state classification, and cleanup. A real saved-candidate regrade separately confirmed visible and hidden OOM failures and container removal. CPU preflight verified all 42 original calibration references against all ten source assertions. The GPU run revalidates the normalized references and checks source model hashes before/after.

## Run

Use one free RTX 3090 through the existing `gpuq` scheduler, reusing the environment. Pass `OPENBLAS_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, and `PYTHONUNBUFFERED=1`. Run `run_v11_r2.py` from this folder. Do not run a second copy against the same output folder.

## Recovery and final artifacts

The first preparation attempt is preserved under `attempts/attempt1-task-policy-mismatch`. The next segment stopped when an infinite generated program exhausted its container memory but the old evaluator returned a generic infrastructure error. The exact code and receipts are preserved under `attempts/attempt2-resource-classification`. Confirmed Docker OOM is now a model failure, with all isolation and resource limits retained.

Job `e68f17623a38` resumes the fixed experiment on one RTX 3090. All 68 generations from the four completed student baseline arms are reused after exact prompt, ordered-ID and hash checks, then regraded; they are never replaced with new answers. `runs/baseline_recovery.json` records provenance. The teacher and intervention stages continue from the fixed data. See `METHOD_CHANGES.md` for the complete rationale and limitations.

## Completed outcome

Job `e68f17623a38` completed with exit code 0. Teacher repair passed 16/17, V5 ordinary repair passed 1/17, and fresh implementation passed 4/17. Mapped teacher, native, random and shuffled activation arms each passed 1/17. Transfer was rejected and no weight patch was written. See [RESULTS.md](RESULTS.md) and [CASE_AUDIT.md](CASE_AUDIT.md) for the complete evidence and interpretation.
