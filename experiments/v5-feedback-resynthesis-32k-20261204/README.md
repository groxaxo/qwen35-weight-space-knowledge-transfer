# V5 feedback resynthesis with a 32k generation allowance

**Completed and audited:** every task-level public and full-success outcome matches the 512-token baseline across all 13 arms. V5 iterative feedback remains at **2/20**, original-student feedback at **4/20**, and the one-attempt teacher reference at **13/20** full successes. The whole run took **88.18 minutes versus 16.36 minutes**. See [RESULTS.md](RESULTS.md) for the measured verdict and its limits.

This experiment repeats the completed 512-token development pilot with **32,768 new tokens per attempt**. A feedback or restart workflow can make at most three attempts, for a maximum of **98,304 generated tokens per task and policy**. EOS can end an attempt earlier; this is an allowance, not a required output length.

The existing V5 step-350 patch is frozen. This experiment evaluates how execution feedback and a larger generation allowance affect coding results. It does not train a new model, add a neuron transfer, or access the original V11 reserved final task set.

## Protocol and comparison

The source protocol is [protocol.json](protocol.json). The parent is the [completed 512-token pilot](../v5-feedback-resynthesis-pilot-20261204/RESULTS.md), stored on the execution host at `../qwen35-feedback-resynthesis-pilot-20261204`, scheduler job `594aa94cde5e`. The parent protocol SHA-256 is `9b7fa3d93aff45ca95aeeb11f85009a204fb79603e9b8e8d365999bad0f35d21`.

Both budgets use the same 20 hand-authored development task families, with three public and four withheld typed-result cases per family. References pass all seven cases; the deliberately faulty external examples fail at least one public case. The copied preflight and fixture receipts are identified in [PARENT_RECEIPT.json](PARENT_RECEIPT.json). They are reused validations, not new model results.

There are 13 arms:

| Group | Checkpoints | Comparison | Decoding |
| --- | --- | --- | --- |
| Single-attempt factorial | Original 0.8B and frozen V5 | Fresh versus anchored source, each with and without execution feedback | Greedy, batches of four |
| Three-attempt workflow | Original 0.8B and frozen V5 | Fresh resynthesis from feedback versus independent restart | Temperature 0.6, top-p 0.95, top-k 20; one task at a time |
| Teacher diagnostic | Original 4B teacher | Fresh generation with the external faulty example's execution feedback | One greedy attempt, batches of four |

For each checkpoint and task, the two workflows share the same first sampled candidate. Subsequent attempts use the same per-task and per-attempt seed policy. The feedback path receives the latest public execution receipt and earlier public receipt history; it does not receive the previous program body. The restart path receives no execution receipt. Public success can stop the policy early. Public pass, case count, resource outcome, code validity, and earliest attempt determine selection. All selections are frozen before selected programs are evaluated against withheld cases.

A full success requires both public and withheld tests to pass. Public-only successes are reported separately. The teacher arm is a diagnostic reference and does not have a matched three-attempt budget.

## Changes from the 512-token run

| Setting | Parent | This run |
| --- | ---: | ---: |
| Maximum new tokens per attempt | 512 | 32,768 |
| Maximum generated tokens across three attempts | 1,536 | 98,304 |
| Maximum accepted source characters | 12,000 | 262,144 |
| Generation persistence | Arm/task progress files | Additional immutable record per physical generation |

The source-character limit was raised so it would not independently reject a valid long response. The CPU container's 512 MiB memory, one CPU, PID limit, 20-second execution timeout, and bounded diagnostic output remain unchanged. Inputs remain capped at 4,096 tokens; rendered feedback at 768 tokens. Thinking remains disabled, as in the parent. No prompt, task, reference, sampling, checkpoint, batching, or sandbox-policy changes were made.

A raw generation is written to `runs/generations/` before public grading. The filename includes arm, task, and attempt. The runner refuses to overwrite retained generations. This is evidence preservation, not automatic resume: a partially completed run must be recovered explicitly without silently resampling or replacing its saved outputs.

## Execution and validation

The run uses the existing `/home/op/miniforge3/envs/ai-toolkit/bin/python` environment on host 12700 and one RTX 3090. Scheduler job **`50b742e428a1`** completed with exit code 0, using GPU 0, UUID `GPU-89c6bfdc-6f42-d312-de77-a9fb1ae370d8`. The runner recorded 5,291.01 seconds, 371 physical generations, and six outputs reaching the 32,768-token ceiling.

Both local model configurations support 262,144 positions. The runner checks that the model context can accommodate the 4,096-token input cap plus the 32,768-token generation cap.

All **23 CPU checks passed** before launch: 16 controller tests and seven focused budget, stopping, persistence, source-size, and three-attempt accounting tests. The budget tests exercise the real generation wrapper with a CPU fake model; they do not claim GPU correctness by themselves. See `runs/cpu_tests.json` and `runs/cpu_tests.log`.

Measured source and data hashes are frozen in the protocol. The exact protocol and runner hashes, GPU identity, and checkpoint hashes are retained in `runs/run_info.json` and `runs/launch_receipt.json`. Model evaluation uses V5 in memory and restores the original last-layer MLP before releasing the student; original checkpoint files are hash-checked before and after evaluation.

The original and V5 files are not included as duplicate model checkpoints. The measured scripts reuse the local V5 experiment and its existing model cache. Publication reproduction instructions identify these host dependencies separately; measured sources are preserved byte for byte.

## Evidence and analysis

The complete, audited evidence is:

- `runs/FINAL_REPORT.json`: arm metrics, paired workflow comparisons, runtime, reported peak live PyTorch allocation, and unchanged-checkpoint receipt. Allocated memory is not total GPU-resident or reserved memory.
- `runs/*_final.json`: every candidate, public receipt, selected candidate, and withheld selected-program result.
- `runs/frozen_public_selection.json`: the selections fixed before withheld scoring.
- `runs/generations/*.json`: retained physical generations.
- `runs/integrity_audit.json`: the offline source, prompt, generation, receipt, selection, and score audit.
- [RESULTS.md](RESULTS.md): measured outcomes, cost, diagnosis, and next development changes.
- `runs/BUDGET_COMPARISON.json` and [runs/BUDGET_COMPARISON.md](runs/BUDGET_COMPARISON.md): the completed matched 32k-versus-512 analysis.
- [runs/LONG_OUTPUT_DIAGNOSTIC.json](runs/LONG_OUTPUT_DIAGNOSTIC.json): the six full-cap responses, repetitive lines, parser outcomes, and three unchanged ASTs.
- [FEEDBACK_COVERAGE.md](FEEDBACK_COVERAGE.md): the public-test blind spot and missing diagnostic fields.
- [REPRODUCE.md](REPRODUCE.md): CPU auditing, model and environment requirements, and a fresh-trial staging procedure that preserves measured source bytes.

For a fresh trial, create a new directory and preserve the complete original evidence. Do not rerun the main runner into an existing populated `runs/generations/` directory.

## Interpretation limits

These are 20 reused development families, not an independent confirmation set or representative coding benchmark. Passing seven fixed examples does not prove a program is generally correct. The authored tasks have not been demonstrated to be semantically disjoint from model training data. The run does not implement the planned 1,000-family study or native contextual WSP compilation.

The parent had 371 physical generations, of which 11 hit the 512-token cap. Neither V5 workflow hit that cap. The 32k run therefore tests whether the larger allowance helps the observed truncated cases and changes downstream feedback trajectories; it does not assume token exhaustion caused all previous failures.

Logical policy token totals count the shared initial candidate in both policies. Physical generation totals deduplicate that work. Allocated generation times reflect batch accounting and should not be summed into a claim of equal actual compute. Use the measured whole-run wall time for the experiment's elapsed duration.
