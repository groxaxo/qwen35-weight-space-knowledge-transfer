# A feedback-coverage gap identified in the frozen baseline

This is a source-and-receipt diagnosis of the completed 512-token development run. It does not change either budget's contracts, prompts, selections or primary scores, and it does not report additional model or candidate execution.

The completed 32k run retains the same six public-pass/withheld-fail arm outcomes and the same selected programs for this family. The V5 workflows again stop on their shared first public pass. See the [completed comparison](runs/BUDGET_COMPARISON.md) and [results](RESULTS.md).

## Observed failure

The `circular_distance_sum` contract asks for shorter circular distances between **consecutive positions in the supplied order**, without closing the path. All six baseline public-pass/withheld-fail arm records sort the positions first, then sum distances between adjacent positions in that sorted sequence.

The affected records are original workflow feedback (selected attempt 3); V5 fresh/no-feedback, fresh/feedback and anchored/feedback (each attempt 1); and both V5 workflows (each attempt 1). The two V5 workflows reuse the same physical first candidate, so these are six arm observations, not six independent generated programs.

The source and full outcomes are retained in the [baseline contracts](../v5-feedback-resynthesis-pilot-20261204/contracts.json), [baseline results](../v5-feedback-resynthesis-pilot-20261204/RESULTS.md), and the six corresponding `runs/*_final.json` files.

## Why the public checks missed it

Two of the three public cases are empty and singleton paths. The only substantive example is `([0, 9, 1], 10) → 3`. Both the correct and sorted orders produce three:

- Required order `0 → 9 → 1`: distances `1 + 2 = 3`.
- Sorted order `0 → 1 → 9`: distances `1 + 2 = 3`.

This case detects the supplied deliberately faulty program's lack of wrapping—its recorded result is 17—but does not detect sorting.

The six selected programs have the same recorded withheld results:

| Input | Required result | Recorded result | Outcome |
| --- | ---: | ---: | --- |
| `([1, 5, 1], 8)` | 8 | 4 | Fail |
| `([0, 4, 2], 5)` | 3 | 4 | Fail |
| `([1, 1, 1], 3)` | 0 | 0 | Pass |
| `([8, 0, 8], 9)` | 2 | 1 | Fail |

Those discrepancies follow directly from the sorting error. The full-contract scorer correctly marks every affected record as a failure.

Source inspection also finds a second error in V5 anchored/feedback: its special case for two positions returns ordinary absolute distance without applying circular wrapping. None of the seven fixed cases has length two, so the saved test results do not exercise that additional defect.

## Consequence for execution feedback

For both V5 workflows, the shared first candidate passed all public checks. Public-only early stopping therefore ended the task after attempt 1, before the feedback policy could receive a failure receipt. A larger generation allowance cannot, by itself, supply feedback that the public checks never produced.

Original feedback received failures from its first two candidates: an incorrect result of one, followed by a `NameError`. Its third candidate fixed those visible failures but retained the undetected sorting error.

Missing public coverage directly prevented detection of this specific fault. It does not prove that an expanded suite would cause the model to fix it, and it does not explain all failures on the other 19 families.

## Concrete next development change

Before another policy comparison, add new examples that distinguish plausible wrong algorithms. Examples for a future development version include:

| Proposed input | Expected result | Distinguishes |
| --- | ---: | --- |
| `([0, 6, 2], 10)` | 8 | Sorting gives 6; absolute-only, closing the path, and all-pairs alternatives give 10 |
| `([0, 11], 12)` | 1 | Two-position circular wrapping; absolute distance gives 11 |
| `([2, 7, 2], 12)` | 10 | Repeated visits and backtracking; sorting gives 5 |
| `([0, 6], 12)` | 6 | Exact half-circumference distance |

These are proposed fixtures, not new measured model results. A small mutation check should verify that the revised public suite rejects sorting, absolute-only distance, closing the path, and dropping half-circumference ties. Similar checks can target the defining invariants of the other families.

Keep the current 512-token and 32k evidence unchanged. Register the revised development suite and a new independent evaluation set before comparing policies again. The existing reused 20-family suite remains development evidence.

This addresses feedback quality within the [V5 implementation plan](../../plans/v5-feedback-resynthesis-20261204/README.md). It is separate from the later causal teacher-state experiments and native contextual WSP compilation; no new weight-transfer result follows from this diagnosis.

## A separate gap in the rendered feedback

The current [generation runner](run_pilot.py) records `stop_reason`, output-token counts, and a sanitized `parse_error`. The [controller renderer](controller.py) reduces every parse, interface, and code-policy rejection to the same generic message. It does not render the stored parser detail or the generation termination reason. This is an information gap in messages for a subsequent attempt; it is separate from the test-coverage failure above.

For a future version, attach a small typed generation record to the candidate receipt and preserve safe parser/interface reason codes. Feedback can then distinguish a token-cap stop, an EOS stop with invalid syntax, a missing required function, an incompatible signature, and a forbidden operation. Report the observed stop and parser outcome separately: reaching the token cap does not itself prove that a program is unusable.

Keep prior source bodies and arbitrary traceback text out of the fresh-resynthesis prompt. Use enums, counts, the required interface, and bounded validated error metadata. Test that each rendered record still belongs to the exact candidate hash and that the restart comparator receives none of this execution evidence.

The first observed 32k repetitive output was in a one-attempt factorial arm, so richer retry feedback would not retroactively change that result. Measure any improvement in a separate registered feedback ablation; keep this budget comparison unchanged.
