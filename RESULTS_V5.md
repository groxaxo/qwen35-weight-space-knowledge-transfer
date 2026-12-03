# Qwen3.5 4B → 0.8B: V5 results

Run completed on December 3, 2026 (NZDT), on one NVIDIA RTX 3090. The selected step-350 patch passed the final gate. No production model was changed.

## Held-out evaluation

| Model | Selected facts | English | Spanish | Preservation controls | Generic-text perplexity |
|---|---:|---:|---:|---:|---:|
| Original 0.8B | 8/54 | 6/36 | 2/18 | 14/30 | 16.8048 |
| V3 | 24/54 | 22/36 | 2/18 | 14/30 | 17.4260 |
| V4 | 32/54 | 26/36 | 6/18 | 13/30 | 17.3804 |
| V5 | 53/54 | 36/36 | 17/18 | 15/30 | 17.0519 |
| Teacher 4B | 42/54 | 31/36 | 11/18 | 28/30 | 8.9955 |

The 54 fact questions are new phrasings of 18 previously selected, source-verified facts, not 54 independent facts. Every row uses the same V5 test. V5 gained 45 correct answers over the unedited student; generic-text perplexity increased by 1.47% versus base, below the 5% cap. One individual control that V3 passed regressed, even though the aggregate preservation count improved. V5 scored 0/6 on the small math control set and 3/6 on Python.

## Method and limits

V5 refines a sparse Weight-Space Programming-inspired patch using gradient-based optimization of answer-token loss on cached final-layer states. It allocates three existing MLP units per fact in layer 23 (zero-indexed); the selected patch changes 165,790 parameter entries. Candidate steps 100, 200 and 350 were compared on validation before the final test. Inference was greedy, with thinking off and a 32-token cap, using strict normalized short-answer scoring.

This measures persistent recall of selected associations, not general knowledge or reasoning transfer and not direct transfer of teacher hidden states. The teacher remains stronger on the small preservation set. The 53/54 should not be compared directly with the original V3 run’s 47/54 because those are different sets of question phrasings.

See the [protocol](experiments/v5/protocol.json) and [aggregate evidence](experiments/v5/aggregate_results.json). This publication contains no model weights, raw examples or hardware identifiers.
