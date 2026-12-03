# V11-r2 changes and scope

## Problems corrected

1. V11 repair prompts omitted execution feedback. The corrected runner provides real execution receipts for the first three predeclared assertions, before the candidate code.
2. V11's calibration positive prompt contained the correct implementation. Both corrected calibration conditions now contain the identical faulty candidate; only visible feedback differs. The correct reference appears solely as the teacher-forced target during calibration.
3. The original 256-token output budget produced unfinished code/docstrings. Every rerun arm receives 512 tokens and the same concise-code instruction. Syntax and policy failures stay in the cohort.
4. The grader rejected the standard-library json module needed for a valid task. The isolated helper now permits json; container isolation is unchanged.
5. Three task/scorer defects were identified by an independent static review of all 40 specifications and 400 assertions: load_and_print_file and generate_report request forbidden I/O/printing while tests only check None returns; generate_all_subsets permits any order but its tests require one order and include inputs outside the stated domain. Those tasks are explicitly excluded in protocol.json.
6. Incomplete execution receipts are now infrastructure failures, including hidden-test failures. They cannot silently count as model failures. Timeouts within declared execution limits remain model failures.
7. Prediction counts and unique task IDs are checked. Copy detection includes malformed raw responses. Initial syntax failures and runtime failures are counted separately.
8. Calibration targets are stripped of docstrings/comments using a syntax-only AST transform, then verified against all ten assertions, matching the requested concise output format.
9. The inherited V6 protocol fields were replaced with a clean protocol for this run. Direction selection, controls, gates and the reserved-test policy are explicit.

## Data flow

The development source contains 40 already exposed tasks. Removing three task-contract defects leaves 37 compatible tasks. Eligibility is determined solely by failure on the three visible tests or by parsing/policy failure: the corrected cohort contains 17 tasks, comprising six syntax/policy failures and eleven parsed runtime failures. Two other known failures affect hidden tests only and cannot select tasks for this repair cohort.

All 42 normalized teacher reference solutions pass the ten source tests. Visible-failure filtering admits 31 fitting pairs and nine causal-validation pairs; the inherited fit/hold assignments are retained. No development examples fit the mapping or choose teacher layer/dose.

## Comparisons

- Original 0.8B student with visible feedback.
- V5 student, same repair prompt without execution receipts.
- V5 student with execution feedback.
- V5 student solving afresh from the same specification and feedback, without the faulty-code anchor.
- 4B teacher with the same execution feedback.
- V5 with a mapped teacher direction, compared with native, random and shuffled-map directions at matched norms.

Every generated repair is scored on the same three visible and seven withheld assertions. Hidden results never enter repair prompts. Teacher prefix-likelihood and executable intervention gates are separate. A sparse output-column weight write is allowed only if every specified transfer and preservation gate passes; it is never promoted from these reused development results.

## Interpretation limits

This rerun changes prompt order, feedback, output budget, target formatting and scoring eligibility together. Improvements show that the corrected package works better on this diagnostic; they do not isolate a single cause. The resynthesis arm is a separate control, not a teacher-transfer result. Improvements that merely complete truncated code are reported separately from repairs of parsed runtime failures.

The source assertions remain imperfect: generate_random_word includes length zero despite a narrower prose domain and has stochastic inequality tests; fetch_user_data's lookup values are supplied by visible examples. The split of assertions does not establish semantic independence or decontamination. No official benchmark score is claimed.

The original 32-task V11 final set stays unread and unscored. Original model files are checked before and after execution. Failed transfer gates produce a negative result, not a promoted checkpoint.

## Interrupted preparation attempt

Job f1cc8024d6e1 was cancelled after the static task-policy audit. Its source, protocol and partial results are preserved under attempts/attempt1-task-policy-mismatch. Those partial scores do not enter the final comparison. Corrected job 2bf450729a66 generated all four student baseline arms on one RTX 3090 (physical GPU 0), then stopped at the infrastructure guard. Its complete generated outputs are retained.

## Resource-failure correction and resumption

A generated even_numbers function contained an infinite generator. The original sandbox returned a generic failure after the container exhausted memory, so the infrastructure guard correctly stopped interpretation of an ambiguous receipt. The evaluator now retains the named container long enough to inspect Docker State.OOMKilled and removes it in a finally block. A memory failure requires an explicit OOMKilled=true; exit status 137 alone is insufficient. Timeouts are separately reported. All original 512 MiB, one-CPU, unprivileged, read-only and no-network limits remain in force.

The exact saved faulty candidate was regraded on both visible and hidden subsets. Both were confirmed memory-limit failures (exit137, OOMKilled=true), and both containers were independently verified removed. This candidate remains failed. The proof is in runs/resource_limit_regrade_verified.json.

Job e68f17623a38 resumes the same fixed experiment on physical GPU0. It verifies the frozen cohort and calibration hashes, exact prompts and ordered task IDs, then reuses all68 original generations across four baseline arms and regrades them. It does not request replacement answers or drop failures. The teacher and intervention stages continue afterward. runs/baseline_recovery.json records original output-file hashes and raw-generation hashes. attempts/attempt2-resource-classification preserves the previous code, protocol and receipts. Resumed runtime and prior-job elapsed time are reported separately.

Thirty-three CPU unit/integration-contract checks passed before resumption. The one real saved-candidate resource regrade is separately recorded; it is not a new model-generation trial.
