# V11-r2: repair feedback and controlled activation transfer

This experiment corrects the V11 repair harness and tests whether a teacher-derived activation direction improves the V5 student under matched repair conditions. The original V11 final-test file is not read. Development tasks were already exposed in earlier experiments, so these results are diagnostic.

**Measured result:** teacher-derived activation transfer did not improve repair: V5 and every intervention arm passed 1/17 tasks. The teacher passed 16/17; V5 rewriting from the specification passed 4/17, with uncertainty that includes no improvement. No weight patch was written or promoted. See [RESULTS.md](RESULTS.md) and [CASE_AUDIT.md](CASE_AUDIT.md) for the complete interpretation.

## What changed

- Three tests are visible before generation; seven other source assertions score the completed outputs without entering feedback.
- Actual visible failure feedback precedes the same faulty implementation. Syntax and policy failures remain eligible.
- Concise code is requested, with greedy generation, a 512-token limit and fixed batches of four for every arm.
- Both calibration conditions contain the same faulty code. They differ in visible execution feedback, with the same verified correct target teacher-forced after the prompt.
- The checker accepts standard-library `json`.
- Confirmed Docker memory exhaustion and execution timeouts remain model failures; unknown infrastructure failures stop scoring. Containers are inspected before unconditional cleanup.
- An independent static review of all 40 task specifications and 400 assertions identified three incompatible or incorrectly scored tasks. Their IDs and reasons are frozen in `protocol.json`.
- Controls include the original student, V5 with and without feedback, V5 rewriting from the specification without faulty code, and the teacher. Activation controls are native, random and shuffled directions with matched norm.
- A weight write is permitted only after the registered teacher, student, alignment and preservation gates pass. These development scores alone cannot promote a model.

## Evidence

Read `RESULTS.md` and `runs/FINAL_REPORT.json` for the completed run. Per-arm JSON files retain the exact prompts, generated code and visible/hidden execution receipts. `protocol.json` records the frozen procedure, task exclusions and known data limitations.

`parent_FINAL_REPORT.json` is the **previous V11 result**, not this rerun's final result. `parent_dev_initial.json` supplies the original candidate programs for matched comparisons. The `parent_run_v11.py` module supplies reusable intervention functions; use `run_v11_r2.py` as the entry point.

## Verify without models

Run `python verify_public_evidence.py` to reconcile the saved prediction counts, preservation scores, acceptance gates, direction norms and all 68 reused baseline generations against the preserved interrupted-run JSON files. This loads no models and uses no GPU.

## Reproduction

The branch includes the V5 reference and preservation data in the sibling [V6 experiment](../v6-causal-coding-neuron-transfer-20261203/README.md). No original model weights are included.

1. Reuse a compatible Python environment; exact observed dependencies are recorded in the sibling `requirements-tested.txt`.
2. Place the pinned official checkpoints under the bundled `v5_reference/models/`, or set `CCNT_V5_REFERENCE` to an existing equivalent V5 reference directory. The sibling `prepare_models.py` can fetch or verify the pinned checkpoints.
3. Ensure the pinned Docker image in `protocol.json` is available. Generated programs execute only in the existing nonprivileged, network-disabled, read-only CPU container.
4. Run the CPU checks:

   ```bash
   python -m unittest test_feedback_tools test_run_contract test_sandbox_limits
   ```

5. For a fresh run, preserve or relocate the published `runs/` evidence before executing. An empty `runs/` causes new generations. Existing matching caches intentionally reuse and regrade the four baseline arms only after exact prompts, counts and task IDs are checked. Work in a separate copy to preserve published evidence. Run with exactly one free RTX 3090 visible, preferably through the host's GPU scheduler:

   ```bash
   env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
     python run_v11_r2.py
   ```

The source run used host 12700, physical GPU 0 and an existing environment. Model hashes are checked before and after execution. `CCNT_ANCHORS` optionally supplies the equivalent anchor file; its default is the sibling V6 `anchors.json`.

## Interrupted-run recovery

Corrected job `2bf450729a66` stopped when generated `even_numbers` code exhausted its 512 MB container limit and the old grader emitted an ambiguous infrastructure receipt. Docker state inspection then confirmed `OOMKilled=true`. Job `e68f17623a38` resumed with the same four saved baseline generations, regraded them with explicit resource-limit handling, and continued the fixed experiment. No candidate was discarded or regenerated to recover from the failure. The source JSON files and the independent CPU-only OOM receipt are included; `runs/baseline_recovery.json` records exact hashes.

## Scope and provenance

These are small, reused function-repair tasks, not an official SWE or general coding benchmark. Tests are not guaranteed to be semantically independent of examples in the original task prose. A prompt or output-format improvement is distinct from demonstrated weight-space transfer.

Dataset: [NVIDIA/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct), revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`, CC-BY-4.0. Each task retains its source identity. Qwen model revisions and file hashes are inherited from the bundled V5 reference.

See [PUBLICATION_NOTES.md](PUBLICATION_NOTES.md) and `SOURCE_PROVENANCE.json` for the two path-only publication edits, source hashes, omitted artifacts and the abandoned partial attempt.
