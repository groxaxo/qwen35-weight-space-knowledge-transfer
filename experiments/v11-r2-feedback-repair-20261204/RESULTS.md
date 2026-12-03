# V11-r2: corrected repair experiment and transfer verdict

## Verdict

**The repair and grading logic was corrected, and the rerun completed. The proposed teacher-to-student activation transfer was unsuccessful on this diagnostic.**

The mapped teacher activation solved **1/17** repair cases, exactly the same passing case as V5 and all three activation controls. It added zero repairs and lost one answer on the existing preservation suite. The causal and acceptance gates rejected it. **No new weight patch was written or promoted.**

The work used one RTX 3090, physical GPU 0 on host 12700, and the existing ai-toolkit environment. Source model files were unchanged after SHA-256 verification. The original 32-task V11 final set remains unread and unscored.

## Results on the same 17 repair cases

Each success requires passing all three visible and seven withheld source assertions. The cohort contains six initially malformed/policy-rejected programs and eleven parsed programs that fail visible execution. These are previously exposed development cases.

| Arm | All 10 tests passed | Rate | Initially malformed/policy cases repaired | Initially parsed runtime cases repaired |
|---|---:|---:|---:|---:|
| Original 0.8B + feedback | 1/17 | 5.9% | 1/6 | 0/11 |
| V5 repair, no execution feedback | 1/17 | 5.9% | 0/6 | 1/11 |
| V5 repair + feedback | 1/17 | 5.9% | 0/6 | 1/11 |
| V5 fresh implementation + feedback | 4/17 | 23.5% | 2/6 | 2/11 |
| 4B teacher repair + feedback | 16/17 | 94.1% | 6/6 | 10/11 |
| V5 + mapped teacher activation | 1/17 | 5.9% | 0/6 | 1/11 |
| V5 + native activation control | 1/17 | 5.9% | 0/6 | 1/11 |
| V5 + random activation control | 1/17 | 5.9% | 0/6 | 1/11 |
| V5 + shuffled-map control | 1/17 | 5.9% | 0/6 | 1/11 |

The fresh-implementation control recovered three additional cases relative to ordinary V5 repair and lost none. Its paired task-bootstrap 95% interval for the difference is **0 to +35.29 percentage points**. This small reused sample does not establish a general improvement. Two of its four successes repaired initially malformed programs, and two repaired parsed runtime failures.

Both the original student and V5 repaired one case, but they repaired different cases. The aggregate result does not support attributing the repair difficulty solely to the V5 factual patch. The teacher solved all six malformed cases and ten of the eleven runtime failures, showing a large teacher–student gap on this specific diagnostic.

The teacher's only failed development case was quicksort_descending. Exact task-level outcomes are in [CASE_AUDIT.md](CASE_AUDIT.md).

## Why the transfer was rejected

Fit-only selection chose teacher attention-block index 27 to student block index 19 at dose 0.5. This is a grouped module-output direction; no individual neuron identity was established.

- Teacher held-out target-likelihood gain: **+0.00238676 nats**, with 95% task-bootstrap interval **[-0.00097605, +0.00589681]**. It did not meet the positive-confidence gate.
- Difference versus the teacher random-direction control: **-0.00079462 nats**, interval **[-0.00358796, +0.00180980]**.
- On the separate nine-task causal holdout, teacher baseline, selected intervention and random control each passed **6/9**, with the same six passing IDs.
- Mapping held-out relative error: **0.989446**, where predicting zero change has relative error 1. Mean cosine similarity: **0.244330**. The map was only marginally better than the zero-change reference.
- All four student activation arms passed **1/17**. Functional transfer recovered zero cases and regressed zero relative to the V5 feedback baseline.
- Functional, native and random generated outputs were byte-for-byte identical to baseline on 16/17 cases; shuffled matched 17/17. None changed the passing set.

| Preservation check | Correct / 60 | Generic validation perplexity |
|---|---:|---:|
| V5 baseline | 54/60 | 18.706806 |
| Mapped teacher activation | 53/60 | 18.706716 |
| Native control | 54/60 | 18.711761 |
| Random control | 54/60 | 18.704506 |
| Shuffled-map control | 54/60 | 18.710275 |

The lost preservation case asks for the next term of 2, 6, 18, 54 and requests only the answer. V5 returned **162**. The mapped activation began an explanation and reached the fixed 32-token limit before giving the answer. This is an observed formatting/budget failure on the reused regression suite.

Hook removal reproduced the saved baseline outputs exactly on all four replay cases for both teacher and student. The generic perplexity bound passed. These checks did not compensate for the failed causal, executable and preservation gates.

## What was fixed

1. Supply real execution feedback before the faulty code, with three predeclared visible tests and seven withheld tests. Hidden results never enter repair prompts or select cohort membership.
2. Keep the identical faulty candidate in both calibration conditions. The correct reference is absent from both input prompts and appears only as the teacher-forced target during calibration.
3. Use a fixed 512-token budget and concise-code instruction for all arms; retain syntax failures and report them separately.
4. Permit the safe standard-library json module in the isolated checker.
5. Exclude three task-contract defects after static review of all 40 source specifications and 400 assertions: two I/O tasks whose tests only check None, and a subset-enumeration task whose ordered assertions contradict its any-order specification.
6. Classify confirmed Docker OOM as a model resource failure. Keep unknown infrastructure failures separate. Preserve the original 512 MiB, one-CPU, no-network, read-only and unprivileged limits.
7. Check prediction counts and unique IDs; detect unchanged malformed outputs; normalize and revalidate calibration target formatting.
8. Replace the inherited stale protocol with explicit fit/hold partitions, matched controls, preservation criteria and a no-promotion rule for reused development results.

## Data and recovery accounting

- Development source: 40 already exposed tasks; three excluded by static review; 37 compatible tasks; 17 eligible from visible failures. Hidden-only failures do not enter the cohort.
- Calibration: all 42 normalized reference solutions pass their ten source tests. Visible-failure filtering retains 31 fitting pairs and nine causal-holdout pairs. Mapping uses 372 fitting token positions and 108 held-out positions.
- The first run was stopped after the task-contract audit. Its partial results are preserved and excluded from final comparisons.
- The next segment generated all four student baseline arms, then stopped when the evaluator could not distinguish a generated infinite loop's OOM from infrastructure failure.
- The resumed run reused all **68 saved baseline generations** after exact prompt, ID and hash checks, regraded them under the corrected evaluator, and completed the teacher and activation stages. No failed generation was replaced or dropped.
- The saved infinite generator was independently confirmed to OOM on both visible and hidden subsets; both containers were verified removed. It remains a failed answer.
- **33 CPU checks pass.** Independent reconciliation checked all nine arms, all 17 task IDs, visible/hidden execution receipts and all 68 recovered generations. There are zero infrastructure failures in the completed comparisons.
- Resumed execution segment: **420.11 seconds**. Prior corrected segment: **159.54 seconds**. The earlier cancelled preparation attempt is separate engineering overhead. These are not end-to-end latency measurements.
- Final job: **e68f17623a38**, completed with exit code 0.

## Limits and next decision

This is a small, reused function-repair diagnostic, with imperfect source assertions and no claim of semantic decontamination, independent benchmark performance, or individual neuron identity. Some random-output assertions can be flaky. A degenerate zero bootstrap interval when all observed paired outcomes match does not establish zero effect on future tasks.

Several prompt, budget and scoring changes were made together. The corrected package yields more interpretable evidence; a change in score relative to V11 cannot be attributed to one isolated modification.

V5 remains the baseline. The evidence supports testing whether teacher components are necessary for successful repair, using ablation and restoration on actual successful repair trajectories, before scaling the number of copied units. The fresh-implementation strategy is a separate workflow control and needs confirmation on untouched tasks. No new model was deployed.

## Evidence

- [Machine-readable final report](runs/FINAL_REPORT.json)
- [Frozen protocol](protocol.json)
- [Complete method changes](METHOD_CHANGES.md)
- [Per-task audit](CASE_AUDIT.md)
- [Fixed-generation recovery](runs/baseline_recovery.json)
- [Confirmed OOM and cleanup proof](runs/resource_limit_regrade_verified.json)
- Raw prompts, outputs and visible/hidden execution receipts are in runs/.
