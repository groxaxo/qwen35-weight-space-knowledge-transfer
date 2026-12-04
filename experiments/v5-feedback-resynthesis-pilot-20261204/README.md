# V5 feedback-resynthesis pilot

Completed development-only experiment based on the [reviewed implementation plan](https://github.com/groxaxo/qwen35-weight-space-knowledge-transfer/tree/43b6a9ad08c77e8ee602e68c4c6a5a16c0440a25/plans/v5-feedback-resynthesis-20261204).

**[Audited results](RESULTS.md):** V5 iterative feedback passed 2/20 full contracts, the same total as V5 restarts. Original feedback passed 4/20 and original restarts 2/20; the teacher diagnostic passed 13/20. The pilot did not establish a V5 feedback benefit. See [BASELINE_AUDIT.json](BASELINE_AUDIT.json) for independently reconstructed metrics.

No new weight edit, official coding benchmark score, or independent confirmation is claimed. The original V11 reserved tasks were not accessed.

## Implemented
- Twenty manually authored, typed Python task contracts. Three public and
  four withheld cases per family. Trusted reference implementations and
  deliberately faulty external implementations are separate from prompts.
  All references and faulty public failures verified in the pinned sandbox
  before generation. These are new engineering fixtures, not a representative
  benchmark or proof of semantic/pretraining disjointness.
- Public-only typed receipts include the actual returned value and nested
  type on a mismatch, expected value, candidate/suite hash, resource outcome
  and sanitized exception. The trusted test computes its result once.
  The existing AST allowlist, restricted CPU Docker image, memory/CPU/PID/
  time limits, no network and cleanup/inspected OOM policy are reused.
- Fresh generation omits the previous source body; anchored arms include the
  identical externally authored buggy code. Factorial arms use fixed greedy
  batches of four and at most 512 generated tokens.
- Three-candidate sampled workflow with per-task/attempt RNG isolation,
  temperature .6, top-p .95, top-k 20. Within each checkpoint the first
  candidate is generated and graded once and shared between feedback and
  no-feedback restart policies. This avoids redundant work without changing
  the logical comparison budgets. Later feedback is derived from the current
  candidate's receipt; no previous source body is included. Only public
  checks select and stop; selected candidates are frozen before hidden scoring.
- User-visible cost includes logical token counts and allocated generation
  time; batching and the shared first attempt mean these are not total device
  occupancy or exact equal-compute comparisons.
- Single fresh-feedback teacher arm is a diagnostic reference, not the
  matched three-attempt teacher workflow.
- Historical 17-task fixture replay uses the saved code, original visible
  tests, and two spec-derived extra public checks for exact random-word
  length and day wraparound. The replay is not rescoring the old benchmark
  and does not generate new model predictions on those cases.

## Reproduction
Reuse existing checkpoints and Python environment on 12700:
`/home/op/miniforge3/envs/ai-toolkit/bin/python`.
The existing V5 patch is hash-verified, evaluated in memory, then restored.
The source model files are never overwritten.

```bash
python3 build_contracts.py   # once in an empty experiment directory
python3 prepare.py           # verify references, freeze inputs
python3 -m unittest -v test_controller
python3 fixture_probe.py
# Submit run_pilot.py to gpuq with count=1 and a genuinely free RTX 3090.
# Existing environment and OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
# MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1.
python3 audit_results.py      # only after FINAL_REPORT.json exists
```

The pilot uses the existing scheduler on GPU 0, job 594aa94cde5e.
Source/data hashes in protocol.json, runner hash in runs/run_info.json.
Use a new output directory for new trials; retain the original raw
generations if a failure requires regrading. Unresolved infrastructure stops
the run rather than discarding a failed sample.

## Planned but not implemented by this pilot
The 1,000-family collection, statistical confirmation and later native
contextual WSP causal intervention/compilation are separate stages.
This pilot is a narrower implementation of packages P0-P2; no additional
sparse parameters or teacher activation mapping are written. A failed or
inconclusive development result does not justify scaling neuron count.
