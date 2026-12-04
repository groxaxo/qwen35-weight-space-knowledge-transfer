# V5 feedback resynthesis: completed 32k comparison

## Verdict

**The 32,768-token experiment completed successfully, but the larger allowance did not improve task success in this development pilot.** Every task-level public-success and full-success Boolean is identical to the 512-token baseline in all 13 arms. V5 with iterative feedback remains at **2/20 full successes (10%)**, the original student with iterative feedback at **4/20 (20%)**, and the one-attempt teacher reference at **13/20 (65%)**.

The main V5 feedback workflow never needed the old 512-token ceiling: its longest output was **484 tokens**, and every generated output in both V5 workflows is identical to the corresponding baseline output. Six candidates in single-attempt controls consumed the entire 32,768-token allowance. Three ended with invalid Python; the other three had exactly the same parsed executable structure as their 512-token counterparts. None passed the public suite.

These results support improving the feedback and task checks before spending more compute on a larger generation ceiling. They do not establish that longer reasoning is generally ineffective: thinking was disabled in both runs, the same 20 development families were reused, and this run did not change the model or train a new transfer.

Primary evidence: [final report](runs/FINAL_REPORT.json), [paired budget comparison](runs/BUDGET_COMPARISON.md), [machine-readable comparison](runs/BUDGET_COMPARISON.json), and [long-output diagnostic](runs/LONG_OUTPUT_DIAGNOSTIC.json).

## What ran

The experiment ran on host 12700 using **one NVIDIA RTX 3090**, GPU 0, UUID `GPU-89c6bfdc-6f42-d312-de77-a9fb1ae370d8`. Scheduler job `50b742e428a1` completed with exit code 0. The measured runner duration was **5,291.01 seconds / 88.18 minutes**. The scheduler interval includes additional launch overhead and is not used as the runner duration.

The existing `ai-toolkit` environment and cached models were reused. The frozen V5 step-350 patch was applied in memory; the original student weights were restored before unloading the student. The original student, teacher, and V5 checkpoint files passed before/after hash checks. No new weight patch was written and no candidate was promoted.

| Setting | 512-token baseline | 32k run |
| --- | ---: | ---: |
| Maximum generated tokens per attempt | 512 | 32,768 |
| Maximum attempts per workflow | 3 | 3 |
| Maximum generated tokens per task and policy | 1,536 | 98,304 |
| Maximum accepted source characters | 12,000 | 262,144 |
| Input token cap | 4,096 | 4,096 |
| Rendered feedback token cap | 768 | 768 |
| Thinking | Disabled | Disabled |
| Development families | 20 | Same 20 |
| Public / withheld cases per family | 3 / 4 | Same 3 / 4 |

The source-character limit was raised to accommodate long responses. The measured comparison therefore includes this compatibility change, as well as immutable per-generation journaling; it is not described as a one-field configuration change. Prompts, model checkpoints, task data, seed policy, sampling settings, batching, and execution sandbox policy were otherwise preserved. Later feedback prompts can change naturally when an earlier response changes.

Single-attempt factorial controls use greedy decoding in batches of four. Iterative workflows use temperature 0.6, top-p 0.95, top-k 20, and one task at a time. The feedback and restart workflows share their first sampled candidate for each checkpoint and task. Each can then make up to two further attempts. A public pass stops that policy; otherwise the frozen public selection policy chooses its candidate. All selections were fixed before withheld scoring.

A **full success** means that the selected candidate passed all three public and all four withheld cases. The teacher diagnostic receives the external faulty example's execution receipt and has only one greedy attempt; it is not a matched three-attempt teacher workflow.

Execution receipts: [scheduler completion](runs/scheduler_completion.json), [scheduler log](runs/scheduler.log), [launch receipt](runs/launch_receipt.json), and [environment receipt](runs/environment_receipt.json).

## Task outcomes

| Checkpoint and arm | Public 512 | Public 32k | Full 512 | Full 32k |
| --- | ---: | ---: | ---: | ---: |
| Original — fresh, no feedback | 1/20 | 1/20 | 1/20 | 1/20 |
| Original — fresh, feedback | 0/20 | 0/20 | 0/20 | 0/20 |
| Original — anchored, no feedback | 2/20 | 2/20 | 2/20 | 2/20 |
| Original — anchored, feedback | 2/20 | 2/20 | 2/20 | 2/20 |
| Original — iterative feedback | 5/20 | 5/20 | 4/20 | 4/20 |
| Original — independent restart | 2/20 | 2/20 | 2/20 | 2/20 |
| V5 — fresh, no feedback | 3/20 | 3/20 | 2/20 | 2/20 |
| V5 — fresh, feedback | 1/20 | 1/20 | 0/20 | 0/20 |
| V5 — anchored, no feedback | 1/20 | 1/20 | 1/20 | 1/20 |
| V5 — anchored, feedback | 1/20 | 1/20 | 0/20 | 0/20 |
| V5 — iterative feedback | 3/20 | 3/20 | 2/20 | 2/20 |
| V5 — independent restart | 3/20 | 3/20 | 2/20 | 2/20 |
| Teacher 4B — fresh, feedback, one attempt | 13/20 | 13/20 | 13/20 | 13/20 |

The paired comparison finds **zero task-level gains and zero losses** from increasing the budget in every arm. This is stronger than merely observing equal totals, but still applies only to these observed task outcomes. The bootstrap interval [0, 0] for an all-tied sample must not be interpreted as proof of population equivalence. The arms share tasks and candidate history; they are not 260 independent observations.

The workflow comparisons within the completed 32k run also retain the baseline conclusions:

| Comparison, first policy minus second | Wins / losses / ties | Difference | Paired 95% bootstrap interval | Exact McNemar p |
| --- | ---: | ---: | --- | ---: |
| Original feedback vs restart | 3 / 1 / 16 | +10 percentage points | −10 to +30 points | 0.625 |
| V5 feedback vs restart | 2 / 2 / 16 | 0 points | −20 to +20 points | 1.000 |
| V5 feedback vs original feedback | 2 / 4 / 14 | −10 points | −35 to +15 points | 0.6875 |

These exploratory, unadjusted comparisons do not establish a reliable V5 improvement. The predeclared V5 feedback development-signal condition was not met. The final report's `development_signal_only: false` denotes that failed threshold; the experiment itself remains development evidence.

## Where the additional compute went

Physical accounting counts each generated candidate once, including each shared workflow initial only once. Logical arm histories reuse those first candidates.

| Measure | 512 | 32k |
| --- | ---: | ---: |
| Logical candidate uses | 411 | 411 |
| Physical generated candidates | 371 | 371 |
| Model generation calls | 236 | 236 |
| Generated output tokens, after EOS trimming | 70,872 | 265,487 |
| Median output tokens | 181 | 181 |
| Outputs longer than 512 tokens | 0 | 12 |
| EOS stops | 360 | 365 |
| Token-cap stops | 11 | 6 |
| Runner wall time | 981.56 s / 16.36 min | 5,291.01 s / 88.18 min |
| Reported peak PyTorch allocated memory | 8,438.39 MiB | 8,438.39 MiB |

The whole 13-arm experiment used **3.75 times as many generated tokens** and took **5.39 times as long**, with no additional full successes. The six capped outputs alone account for 196,608 output tokens, approximately 74.1% of the 32k run's total.

These whole-experiment ratios are not a measured slowdown of the V5 feedback workflow. Its logical output-token total stayed at 12,219, its maximum output remained 484 tokens, and its allocated generation time was 174.804 seconds versus 177.668 in the baseline. V5 restart likewise retained 12,329 logical output tokens and a 460-token maximum. These single-run timing differences do not establish a speed improvement.

Recorded output-token counts include EOS but exclude padding after EOS. Batched decoding can continue computing while a different batch member is still generating, so these counts are not FLOP estimates. Per-candidate generation seconds allocate batch time; the whole-run duration also includes loading, grading, and hashing.

The memory figure is PyTorch's reported peak live allocation, not total GPU-resident or reserved memory. It must not be used as an assertion that the whole run needed only 8.24 GiB of VRAM. The log records six recovered allocator warnings; the job completed with no traceback or fatal GPU out-of-memory error. Backend and allocator details are retained in [backend_source_receipt.json](runs/backend_source_receipt.json).

### The six full-cap responses

All six were selected single-attempt factorial candidates. None passed the public tests, and none became a full success.

| Arm and family | Extracted source characters | Nonempty / distinct stripped lines | Outcome |
| --- | ---: | ---: | --- |
| Original, anchored/no feedback — circular_distance_sum | 111,391 | 1,883 / 56 | Valid Python; same AST as 512 |
| Original, fresh/feedback — quote_aware_fields | 125,842 | 3,544 / 26 | Invalid Python |
| V5, anchored/no feedback — circular_distance_sum | 112,503 | 1,762 / 19 | Valid Python; same AST as 512 |
| V5, fresh/feedback — allocate_shares | 92,999 | 2,730 / 92 | Valid Python; same AST as 512 |
| V5, fresh/feedback — coalesce_sensor_runs | 145,735 | 1,446 / 45 | Invalid Python |
| V5, fresh/no feedback — coalesce_sensor_runs | 108,604 | 2,869 / 30 | Invalid Python |

The post-run diagnostic strips each raw-output line and counts exact repetition. For the three valid responses it also compares SHA-256 hashes of Python's parsed AST with source locations excluded. Equal ASTs show that the added text did not change the parsed executable structure; they are not a general-purpose semantic-equivalence proof. Repeated comments and branches explain much of the extra output in these cases.

All six sources exceeded the old 12,000-character limit. Three passed syntax/interface policy, but none passed the public suite. No successful selected candidate depended on accepting a source longer than the old limit. This is an observed compatibility check, not a simulated rerun of the old source gate.

### What changed in the other candidates

Of 371 matched physical candidates, **357 had identical decoded output**. Eleven longer outputs had the baseline decoded string as a proper prefix. The other three changes were original-student feedback retries after different earlier execution receipts: `quote_aware_fields` attempts 2 and 3, and `rolling_peak_indices` attempt 2.

Four later prompts changed; three produced different text and one produced the same text. All three non-prefix divergences belong to these changed-prompt trajectories. The first-generation prompts, seed policy, and decoding settings were preserved. Only decoded strings were saved, so a string prefix cannot certify identical first-512 token IDs.

Five previously capped sampled outputs reached EOS and became valid code with the larger allowance, reducing physical invalid-code candidates from 14 to 9. None of those five passed all public tests. Some partial public-case counts and selected attempts changed, but no selected task became a full or public success that had previously failed. The larger allowance therefore relieved some truncation without improving task-level correctness.

Candidate execution timeouts increased from one to two physical candidates. The longer original-student `quote_aware_fields` shared first attempt became executable but timed out; it was never selected. It appears in both logical workflow histories, which makes the logical resource-failure count three. The existing `schedule_retry_slots` restart timeout retained the same generated source. These are recorded candidate failures, not scheduler or GPU failures.

## What this suggests changing next

### 1. Make the public tests detect plausible wrong algorithms

The saved evidence exposes a concrete feedback blind spot in `circular_distance_sum`. All six public-pass/withheld-fail arm records sort the input positions, although the contract requires preserving their supplied order. The substantive public example gives the same answer after sorting, so those tests do not detect the defect.

Both V5 workflows pass the public suite on their shared first candidate and stop before receiving any failure feedback. Increasing the generation ceiling cannot supply a failure receipt that those checks never produce.

A future development version should add order-sensitive, backtracking, two-position wrap, and half-circle cases, then verify that deliberately wrong implementations fail. For example, `([0, 6, 2], 10)` should return 8; sorting returns 6. The complete diagnosis and proposed examples are in [FEEDBACK_COVERAGE.md](FEEDBACK_COVERAGE.md). These proposed checks do not alter the present scores.

### 2. Preserve useful diagnostic information in the feedback

The runner stores the generation stop reason and a sanitized parser outcome, but the renderer currently collapses parse, interface, and code-policy rejection into a generic message. A future typed receipt should keep generation termination separate from parser/interface reason codes, with bounded safe metadata and exact candidate-hash binding.

This would let a retry distinguish a token-cap stop, EOS with invalid syntax, a missing function, or an incompatible interface. It would retain fresh resynthesis without copying the previous program body. The restart comparator must remain free of execution feedback.

The observed full-cap cases were single-attempt controls. Richer retry feedback would need its own registered comparison; it cannot retroactively change these outcomes.

### 3. Measure a focused feedback change before increasing experiment size

Freeze revised public checks and a new independent confirmation set before another policy comparison. Keep original student, frozen V5, and a matched restart comparator. First test the added diagnostic fields and coverage separately so their effects can be attributed. Keep the 32k allowance available while recording actual token use and termination; consider a registered repetition-stop ablation only as a separate policy change.

Save generated token IDs and per-stage memory/timing measurements in that future runner. Then proceed to the [existing implementation plan](../../plans/v5-feedback-resynthesis-20261204/README.md)'s teacher-state causal targets and native contextual WSP compilation only after the corresponding gates are met. The current run supplies no evidence of a new neuron mapping or transfer.

## Validation and reproducibility

All **23 CPU checks** passed before launch: 16 controller tests plus seven budget, stopping, persistence, source-size, and three-attempt accounting checks. The real GPU run then exercised the 32,768-token ceiling on six physical outputs.

Post-run CPU analysis passed:

- [Integrity audit](runs/integrity_audit.json): 13 complete arms, 20 tasks, 260 selected programs, 411 logical attempts, 255 selected withheld sandbox calls, source/prompt/raw/receipt hashes, public selection reconstruction, and recorded checkpoint integrity.
- [Budget comparison](runs/BUDGET_COMPARISON.json): both complete runs reconciled, including every physical generation journal, identical task/model receipts, paired outcomes, and shared-candidate accounting.
- [Long-output diagnostic](runs/LONG_OUTPUT_DIAGNOSTIC.json): all six cap outputs, source lengths, repetition counts, parser validity, and the three equal AST pairs.

These audits reconstruct saved evidence; they do not load a model, replay inference, or reexecute candidates. The original run performed the candidate executions and checkpoint rehashes. [REPRODUCE.md](REPRODUCE.md) distinguishes offline validation from staging an independent fresh GPU trial.

Key evidence hashes:

| Artifact | SHA-256 |
| --- | --- |
| Measured runner | `13b1d8d4b0e261d46c9e98bb9089c9e5e836b486cdfee1ac54029a61e8794d14` |
| Frozen 32k protocol | `be75fcf4fe2c56acafb05dda2fc3a04a7d6016dad4f62021811649352e52cc8c` |
| 32k final report | `54bc5122e534227aef5d3a0e4e480e4b48bd0ff0453969c845bcc24ca0c3b9df` |
| Parent 512 final report | `9215ac8b3ac8106b0796459f540f9d81fb0d2dbf417a89290d5c4a4335120ef8` |

## Limits of the conclusion

The 20 hand-authored families are reused development data, not an independent benchmark or the planned 1,000-family study. Seven fixed cases cannot establish general program correctness, and task disjointness from pretraining data has not been demonstrated. The teacher reference has a different attempt budget. The exploratory intervals and tests are unadjusted for multiple comparisons.

Thinking was disabled throughout. Raising an output ceiling does not force the model to use it or introduce a different reasoning policy. The result answers whether this larger allowance helped the frozen implementation on this pilot: **it did not improve any task-level success outcome, and it substantially increased the whole experiment's cost.**

The original V11 reserved final set was not accessed. Existing V5 weights, measured prompts and task files, and both runs' complete candidate histories are preserved.
