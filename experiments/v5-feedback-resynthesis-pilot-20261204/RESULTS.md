# Audited results: V5 feedback resynthesis, 512-token baseline

Recorded on 4 December 2026 (client date). Job `594aa94cde5e` completed with exit code **0** on one NVIDIA GeForce RTX 3090.

## Verdict

**This pilot did not establish a benefit from the V5 feedback workflow.** It passed **2/20 full contracts**, the same total as V5 independent restarts; the paired difference was **0 percentage points**, with a 95% bootstrap interval of **−20 to +20 points**. Original-model feedback passed **4/20**, compared with **2/20** for original-model restarts. That difference also remains uncertain: **+10 points**, interval **−10 to +30**. These are results on 20 hand-authored development families.

The generation cap did truncate some candidates, but **360/371 physical generations (97.0%) stopped at EOS**. The two V5 iterative workflows had **zero token-cap events across 115 logical attempts**. A 32,768-token allowance can test truncation sensitivity, but these results do not support treating a short token budget as the main explanation for V5's workflow failures.

The existing offline audit passed, and a separate reconstruction agrees with the stored metrics and all seven paired comparisons. No original checkpoint changed; no new weight patch was written or promoted.

Sources: [measured final report](runs/FINAL_REPORT.json), [persisted integrity audit](runs/integrity_audit.json), and [independent reconstruction](BASELINE_AUDIT.json).

## Experiment and scoring

The frozen [protocol](protocol.json) defines 20 task families with **three public tests and four withheld tests per family**. Full success requires the selected program to pass all public and withheld tests. Candidate selection uses public results only; [all public selections were frozen](runs/frozen_public_selection.json) before withheld scoring. The original V11 reserved final set was not accessed.

The eight factorial arms cross the original or V5 checkpoint with presence or absence of an external faulty candidate and its public failure feedback. Each task receives one greedy candidate, up to 512 new tokens, using batches of four. “Fresh” excludes the faulty candidate from the prompt; “anchored” includes it. The feedback receipt for these factorial arms comes from the same external faulty candidate, so this is distinct from feedback on the model's own prior attempt.

The four iterative workflow arms compare feedback-guided fresh resynthesis with independent restarts. Both receive at most **three sampled candidates per task**, each capped at **512 new tokens**, for a nominal maximum of **1,536 generated tokens per task**. Temperature is 0.6, top-p 0.95, and top-k 20. A common first sampled candidate is reused between the two policies for each checkpoint and task; later attempts use common per-task/per-attempt seeds. The workflow stops on a public pass. Selection otherwise follows the documented public pass/count/resource/validity/earliest rule. The fresh feedback path receives test feedback and excludes the previous code.

The teacher arm is a single matched greedy fresh-feedback diagnostic reference. Its score does not by itself measure knowledge transferred into the student.

## Complete arm results

Full and public scores both have a denominator of 20 task families. EOS and cap counts refer to **logical attempts** in each arm. Output tokens include every attempt accounted to that arm, including shared initial work in both iterative policies.

| Arm | Full pass /20 | Public pass /20 | Attempts | EOS | Capped | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original · fresh · no feedback | 1 | 1 | 20 | 20 | 0 | 4,450 |
| Original · fresh · feedback | 0 | 0 | 20 | 19 | 1 | 4,373 |
| Original · anchored · no feedback | 2 | 2 | 20 | 19 | 1 | 1,875 |
| Original · anchored · feedback | 2 | 2 | 20 | 20 | 0 | 1,895 |
| Original · iterative feedback | 4 | 5 | 58 | 56 | 2 | 13,515 |
| Original · independent restarts | 2 | 2 | 58 | 53 | 5 | 13,775 |
| V5 · fresh · no feedback | 2 | 3 | 20 | 19 | 1 | 4,883 |
| V5 · fresh · feedback | 0 | 1 | 20 | 18 | 2 | 4,651 |
| V5 · anchored · no feedback | 1 | 1 | 20 | 19 | 1 | 1,789 |
| V5 · anchored · feedback | 0 | 1 | 20 | 20 | 0 | 1,892 |
| V5 · iterative feedback | 2 | 3 | 57 | 57 | 0 | 12,219 |
| V5 · independent restarts | 2 | 3 | 58 | 58 | 0 | 12,329 |
| Teacher · fresh · feedback | 13 | 13 | 20 | 20 | 0 | 2,227 |

The teacher reference passed **13/20 full contracts**. V5's main feedback path passed **10%**, original feedback **20%**, and the teacher diagnostic **65%** on this development suite. These rates refer to fixed tested cases, not general program correctness.

Every public-pass/withheld-fail observation concerns `fr-pilot-circular_distance_sum`: original iterative feedback; V5 fresh/no-feedback; V5 fresh/feedback; V5 anchored/feedback; and both V5 iterative policies. This is why the public-only score is higher than the full score in those six arms.

## Paired statistical comparisons

Comparisons pair the same 20 task families. Intervals use **10,000 paired bootstrap resamples**, seed **20261204**. Positive differences favor the named comparison arm. Exact McNemar p-values are two-sided and unadjusted. All values below were independently reconstructed from saved per-task outcomes.

| Comparison | Wins / losses / ties | Difference (pp) | 95% bootstrap CI (pp) | Exact McNemar p |
|---|---:|---:|---:|---:|
| Original: feedback − restart | 3 / 1 / 16 | +10 | [-10, 30] | 0.625 |
| Original: fresh feedback − fresh no feedback | 0 / 1 / 19 | -5 | [-15, 0] | 1 |
| Original: fresh feedback − anchored feedback | 0 / 2 / 18 | -10 | [-25, 0] | 0.5 |
| V5: feedback − restart | 2 / 2 / 16 | +0 | [-20, 20] | 1 |
| V5: fresh feedback − fresh no feedback | 0 / 2 / 18 | -10 | [-25, 0] | 0.5 |
| V5: fresh feedback − anchored feedback | 0 / 0 / 20 | +0 | [0, 0] | 1 |
| V5 feedback − original feedback | 2 / 4 / 14 | -10 | [-35, 15] | 0.6875 |

No comparison establishes an improvement on these observations. The `[0, 0]` bootstrap interval for V5 fresh feedback versus anchored feedback arises because both arms had zero observed full successes; it is not evidence of equivalence or a population-level zero effect. With only 20 development families, the other wide intervals also permit substantial benefit or harm.

## Token accounting and truncation

| Accounting basis | Generations / attempts | EOS | Token cap | Output tokens |
|---|---:|---:|---:|---:|
| Logical arm accounting | 411 | 398 | 13 | 79,873 |
| Physical generation accounting | 371 | 360 | 11 | 70,872 |

The paired iterative policies contain **80 logical shared-initial entries**, representing **40 physical generations**: one per checkpoint and task. Deduplication uses `(checkpoint, shared_initial, task_id)` for those entries and `(arm, task_id, attempt)` for all others, asserting duplicate raw-response hashes and seeds match. This removes 40 duplicated logical entries and two duplicated capped candidates.

The original iterative feedback arm had two capped first attempts; the restart arm shares those two and adds three capped retry attempts. The V5 iterative feedback arm ended at EOS in **57/57** attempts and V5 restarts in **58/58**. The teacher ended at EOS in **20/20**. Every recorded capped attempt used all 512 allowed output tokens.

Detailed cap cases and their selection status are preserved in [BASELINE_AUDIT.json](BASELINE_AUDIT.json). Reaching the cap is not identical to losing a valid answer: some capped outputs still parsed but failed tests. Conversely, an EOS stop indicates normal model termination, not correct code.

A 32k rerun on these same families is a **development comparison**. It should report its actual stopping reasons, generated-token use, and any other changed execution conditions. Reusing this suite does not provide an independent confirmation set.

## Integrity, failures, and recovery

The persisted [offline integrity audit](runs/integrity_audit.json) verifies source and data hashes; prompt construction; public-only selection; raw/candidate/receipt hashes; sequential attempts and token limits; shared initial candidate identity; withheld suite and selected-candidate identity; scoring counts; and paired wins/losses. Its verified scope includes:

- **13 arms**, **20 families**, and **260 selected programs**.
- **411 logical attempts** and **395 logical public sandbox executions**; invalid parsed candidates do not execute.
- **255 selected withheld sandbox executions**; five selected candidates failed parsing.
- The historical 17-fixture probe, including the two newly detected fixtures.
- Unchanged original checkpoint receipts and preservation of the V5 standard.

A separate reconstruction recomputed every aggregate metric, EOS/cap count, physical generation count, and all seven paired statistics. These checks read saved evidence; they do **not** replay inference or independently rerun candidate code.

There were **zero recorded infrastructure errors**. One generated candidate timed out inside its execution limit: original independent restarts, `fr-pilot-schedule_retry_slots`, attempt 3. It is classified as a candidate resource failure, not a harness error.

The completed workflow evidence is intact. For longer future runs, the 512 runner's intermediate recovery behavior is worth improving: it overwrites a role-level current raw file while accumulating a task's history in memory. A crash mid-task may therefore lose earlier unsaved attempts. Persisting unique raw records for each arm, task, and attempt addresses that recovery risk.

## Runtime and provenance

| Item | Recorded value |
|---|---|
| Job | `594aa94cde5e` |
| Completion | Exit 0 |
| Host | 12700 |
| GPU | NVIDIA GeForce RTX 3090, one device |
| CUDA visible device | `GPU-89c6bfdc-6f42-d312-de77-a9fb1ae370d8` |
| Runtime | 981.56 seconds (16.36 minutes) |
| Peak PyTorch allocated memory | 8,438.390625 MiB |
| Existing Python environment | `/home/op/miniforge3/envs/ai-toolkit/bin/python` |
| PyTorch | `2.13.0+cu130` |
| Seed | 20261204 |
| Maximum output / candidate | 512 tokens |
| Maximum iterative output / task | 1,536 tokens |
| Original checkpoints unchanged | Yes |
| New weight patch written | No |
| Promotion | No |

Peak memory is PyTorch's maximum allocated memory, not a separate measurement of whole-device resident usage. Generation durations in the raw report allocate batch time per candidate and charge shared initial work logically to both policies. They are not additive independent GPU wall times, nor proof of equal actual compute.

The full model shard hashes are in [run_info.json](runs/run_info.json) and [BASELINE_AUDIT.json](BASELINE_AUDIT.json). The protected V5 baseline SHA-256 recorded by the protocol is `d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960`.

### Source and evidence hashes

These hashes identify the measured implementation and evidence. Report creation did not modify measured source, protocol, inputs, raw outputs, or final results.

| File | SHA-256 |
|---|---|
| `contracts.json` | `ad0ae19e4e3e50a8839e48782f9ad14e9343a834a10e60ddc7c183a2adc139f5` |
| `PLAN_PROTOCOL.json` | `79c826a7b23dbfc3ab6afc17ba8f860a760c054afda01889540d2a8a22d4ec65` |
| `controller.py` | `eaab64ffd8f4ada6595945bfa72dace8fdc4f01dd95a425c5226e67bb55b2764` |
| `sandbox.py` | `7ba9e214b2400a883ce98f69d23d78578e922771aaca6ea8e29e6047fa8373b9` |
| `pilot_common.py` | `b95de3b91f84bffd796bd19362ea1874090e765efcbd1e8b92ea6c7d504a38a7` |
| `build_contracts.py` | `9bdba6a6de088c96eb1576236ab56b005ce359febac3da0d8209c4e51ae8a674` |
| `prepare.py` | `0636f15eb2822981f8bee605fcd62f6072b7fbca020a798de4ae15a8dd179c39` |
| `run_pilot.py` | `70f5409bd36148ad437474faa4d4bc83269b9d99b4c7a8ba130ad1a6eaf1e2e1` |
| `audit_results.py` | `72b2b6f0df969c9de07e3b944cc8347e13cd3551cc73bdf05f372c126c075f88` |
| `protocol.json` | `9b7fa3d93aff45ca95aeeb11f85009a204fb79603e9b8e8d365999bad0f35d21` |
| `public_contracts.json` | `3a2970eba5540e9a55e65ddb6923d6482292cfcb0245e184d153c754012b2515` |
| `withheld_grading.json` | `03e2b60a620f998dc525e9d806473044a2a48bac667f9af55d223566cbc063d0` |
| `reference_candidates.json` | `b9006a2c501d6a97af7114cbe280bc34d213798299e1db427ae88187fa160b7a` |
| `runs/FINAL_REPORT.json` | `9215ac8b3ac8106b0796459f540f9d81fb0d2dbf417a89290d5c4a4335120ef8` |
| `runs/frozen_public_selection.json` | `75fad9e955440951aad017f08e2e3845bf33eba3988a044e1d52e0e42abe2c4b` |
| `runs/run_info.json` | `a7092c3faf2cdfe79ec220230441af180b556e6ca9d90f298f9529534b4ab358` |
| `runs/integrity_audit.json` | `2d2c6bcb188802fcff53375f42a5ee8a61e17296d79bda4000e9767640ea1068` |

## Interpretation limits and report semantics

These are **20 hand-authored development task families**, with seven fixed checks each. They are neither representative benchmark coverage nor independent confirmatory evidence. Passing the checks does not prove a program correct for all inputs. This experiment evaluates inference-time feedback and the existing V5 state; it does not implement a new native contextual WSP target, additional donor mapping, or a new weight-transfer optimization. No SWE-Pro claim follows from this pilot.

The raw report's `development_signal_only` field means “the prespecified development-signal threshold was met”: V5 feedback must exceed restarts by at least 5 percentage points and have a positive bootstrap lower bound. Its value is **false** here. The field name should not be interpreted to mean these results are confirmatory when the flag is false. A future schema can name this flag `development_signal_threshold_met`; the measured report is retained unchanged.

The operational result is a complete and internally consistent pilot. The efficacy result remains **no established V5 feedback benefit**, with most generations ending normally before the cap. The longer-budget experiment should be assessed against those measured facts.
