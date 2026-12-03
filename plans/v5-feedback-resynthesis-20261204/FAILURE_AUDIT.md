# Remaining fresh-implementation failures

**Scope:** retrospective audit of the frozen V11-r2 development run. Proposed repairs below have not been executed as a new model experiment. No historical test, score, candidate or exclusion is changed.

The fresh-feedback arm passed 4/17 tasks. Of its 13 failures, 11 fail a visible check or cannot complete visible execution; two pass all three visible assertions but fail withheld checks. The 4B teacher passes 12 of these 13 tasks. All 13 fresh candidates have identifiable implementation defects; none is dismissed as a proven grader false negative.

## Evidence

Immutable experiment commit: [9e98ae08b4eb0cb6eeadc3950201d536210738b5](https://github.com/groxaxo/qwen35-weight-space-knowledge-transfer/tree/9e98ae08b4eb0cb6eeadc3950201d536210738b5/experiments/v11-r2-feedback-repair-20261204).

Primary files: runs/v5_resynthesis_feedback.json, runs/frozen_dev_cohort.json, runs/teacher_feedback.json, runs/v5_feedback.json, protocol.json, feedback_tools.py and pilot_common.py. [evidence_snapshot.json](evidence_snapshot.json) records the source hashes and an extracted per-case summary.

V/H below counts passed assertions out of three visible and seven withheld. A parse rejection or resource termination is shown as such, not as an invented assertion count.

## Per-case findings

| Function / task ID | Observed defect | V/H | Teacher | Proposed general mechanism |
|---|---|---|---|---|
| robot_movement / oci-d9daeaea3ed24d261fd8 | Repetitive, incomplete fenced output. It reverses U's vertical change, repeats branches for Á, and never supplies a complete return path. The parser reports line-1 syntax failure because the fence is unfinished. | Parse rejection | Pass | Record stop reason and repetition; improve extraction diagnostics; bounded fresh retry; cover directional changes using declared examples/properties. |
| generate_random_word / oci-7d4139ef512daedf117d | Returns a deterministic slice of the alphabet. Repeated calls are identical, and requests above 26 characters are too short. The length-100 assertion checks lowercase but misses exact length. | 3/3; 5/7 | Pass | Enforce length and character properties; define a controlled stochastic contract; replace fragile pairwise-inequality grading in a new task version. |
| match_brackets / oci-8f82f57958c93fabf33b | Compares the stored opening bracket directly with the closing character, rejecting balanced nonempty strings. | 1/3; 4/7 | Pass | Return actual versus expected on visible balanced examples; require correct partner mapping and empty-stack completion. |
| generate_json_response / oci-ad59b15337aa77e156bc | Calls json.dumps without importing json, despite the earlier feedback naming the missing symbol. | 0/3; 0/7 | Pass | Preserve the current NameError as structured dependency evidence; require a self-contained replacement. The corrected grader already permits json. |
| top_n_frequent_words / oci-2fe85dc46e165dd9b38d | Counts and sorts correctly but discards counts in its return value, producing strings rather than (word, count) pairs. | 0/3; 2/7 | Pass | Capture actual value and nested return types; connect the mismatch to the explicit output contract. |
| count_unique_characters / oci-70d29cf5963d80fe9749 | Filters alphabetic characters but never lowercases them, although its own docstring says case is ignored. | 2/3; 4/7 | Pass | Case-invariance checks from the stated contract; show the mixed-case visible input and actual count. |
| quicksort_descending / oci-77309a59fbcb94860b2c | Computes recursive left/right arrays, then merges two newly initialized empty arrays, returning [] for nontrivial inputs. It also mutates the input. | 0/3; 2/7 | Fail | Check order, output length, multiset preservation and declared mutation behavior. Verify teacher solutions: this teacher partitions arr[1:] and never restores the pivot. |
| word_frequency / oci-cc2e47fa0f24913147f5 | Removes spaces, joining separate words; leaves some punctuation; raises ValueError on empty input. | 0/3; 1/7 | Pass | Show current tokenization failures and actual dictionary; preserve whitespace boundaries; clarify punctuation and empty-input semantics before new scoring. |
| calculate_bonus / oci-c72460c51bfacb541dba | Uses 10.0 and 15.0 multipliers where the contract requires 0.10 and 0.15. A formerly passing above-target example regresses. | 1/3; 2/7 | Pass | Report numeric expected/actual values and branch identity; retain the best public candidate across rounds. |
| format_time / oci-90faaa14db7dfa2131df | Computes hours without modulo 24. The prose explicitly supplies 86400 → 00:00:00, but that sample is absent from the three visible assertions. | 3/3; 3/7 | Pass | Add supplied examples to the predeclared public suite; cover day boundaries before allowing an early stop. |
| find_longest_common_substring / oci-bee59bb4ef6827b41469 | Duplicates the function and recurses without decreasing the problem: unchanged arguments in one branch, one swap into that branch in the other. | 0/3; 1/7 | Pass | Refresh feedback to the current RecursionError; diagnose nondecreasing recursion; avoid carrying only the original syntax error into another attempt. |
| longest_valid_parentheses / oci-f5980d75a4ab6ae4c728 | Returns the number of unmatched openings, rather than the length of the longest valid contiguous substring. | 0/3; 1/7 | Pass | Make the required objective explicit through visible input/output evidence; use examples that distinguish balancing from longest-span computation. |
| even_numbers / oci-07aea088f7ebd124b7a8 | Increments end inside while end >= start; an even end is yielded indefinitely. Tests materialize the generator as a list. | Confirmed OOM in both subsets | Pass | Advance a yielded value toward a fixed bound; bounded-consumption diagnostics; retain the failed candidate and its resource receipt. |

## What can be acted on without hidden answers?

All central defects above are supported by the supplied specification, visible evidence, or a static property of the generated code. However, the existing feedback renderer does not surface those facts equally well.

- The tuple-shape, case-normalization, percentage, bracket and substring-objective defects are already exposed by visible assertions.
- The missing json import is explicitly named by feedback. It is a model failure in this run, not the earlier sandbox allowlist problem.
- Randomness and day wraparound are requirements in the problem statement. Their absence from the public checks makes visible-only stopping inadequate; this does not justify revealing withheld tests.
- The nonterminating generator and recursion are new defects in the fresh candidate. Feedback about the original candidate is stale.
- The teacher's missing quicksort pivot demonstrates why teacher output is a proposal requiring verification.

For new tasks, curator-authored public properties must be fixed before generation and provided equally to every arm. The audited hidden failures may guide engineering fixtures, but those fixtures cannot later be represented as untouched evaluation.

## Test-contract weaknesses

Several tasks have prose/test domain disagreements: zero length where the prose starts at one, empty inputs under minimum-length wording, nonpositive bounds, floating-point inputs to integer-described sorting, and durations beyond a stated range. Normalize contracts before constructing new splits.

The random-word inequality assertions can fail a legitimate random generator. The current fresh candidate nevertheless has independent defects: deterministic output and incorrect requested length. A revised oracle needs an explicit stochastic requirement and a calibrated rejection rule; a single seeded expected string would test an arbitrary implementation rather than general randomness.

The three excluded V11-r2 tasks remain excluded from the historical measurement: load_and_print_file and generate_report require side effects incompatible with the pure-function protocol, while generate_all_subsets has an ordering/domain mismatch. Do not silently add them back after custom repairs.

The successful fetch_user_data case also has a limitation: the lookup table is missing from its prose, and the three visible assertions supply the three values. That success is not strong evidence of general coding ability.

## Feedback and parsing differences

The old renderer includes test source and exception text but does not provide structured observed results, nested types or violated properties. The planned receipt schema should capture the function result once and attach it to its candidate hash.

The unclosed robot fence causes an imprecise first-line syntax report. A tolerant extractor can identify the code region for diagnostics, but cannot make the unfinished and semantically incorrect body a passing program. No exact token-cap event should be claimed without token counts and stop metadata.

Current-feedback refresh is particularly important for:

- find_longest_common_substring: original syntax failure becomes nontermination.
- word_frequency: the original missing dependency becomes incorrect tokenization.
- calculate_bonus: the new generation introduces percentage scaling errors.
- even_numbers: original assertion failures become an unbounded generator.

## Denominators and interpretation

The historical complete arm remains 4/17, with six visible passes. The two visible-pass/withheld-fail cases are exactly generate_random_word and format_time. A controller that merely retries the eleven visible failures does not resolve this coverage gap.

The recorded fresh-vs-repair improvement has three wins, no losses and fourteen ties, but the task set is small, selected and repeatedly exposed. The missing fresh-without-feedback control prevents attribution to feedback. Original 0.8B was not evaluated with the fresh workflow, so the result also does not establish a V5-specific coding advantage.

No new improvement percentage, repaired-case count, benchmark score or successful neuron transfer is claimed by this audit.
