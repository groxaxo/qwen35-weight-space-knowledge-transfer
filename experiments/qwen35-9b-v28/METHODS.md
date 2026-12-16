# V28 methods

The study asks whether inference changes raise the accuracy of frozen Qwen3.5-9B, and whether the previously fitted V23 teacher-feature adapter provides a benefit over matched controls. The protocol was recorded locally at 06:51:12 UTC on 16 December 2026, before the workers generated evaluation outputs. Its SHA-256 digest is `062545352b3ce99c61876d258609b7f08c0997fc8c2a140c619ea784f161137b`. [Registration](run/protocol.json)

## Evaluation panels

The fresh panel has 40 questions from each of six generators and two wordings per family. The generator seed is `28121601`. The development seed is `28121603`.

| Family | Task | Answer check |
| --- | --- | --- |
| Spatial | Follow relative turns and distances and report the destination | Coordinate tracking and complex-number rotation |
| Sequence | Apply swaps, reversals and rotations to eight letters | Direct string operations and the composed index permutation |
| Paths | Count monotone lattice paths with blocked intersections | Dynamic programming and inclusion-exclusion |
| Trace | Predict a small Python loop's printed integer | Direct simulation and an equivalent arithmetic recurrence |
| Deduction | Find a unique order from precedence and distance clues | Exhaustive check of all 720 permutations |
| Rules | Report the closure of a set of multi-input activation rules | Topological calculation and repeated forward chaining |

The public panel uses seed `28121602` to select 20 items from each of ten BIG-Bench Hard tasks. They cover boolean expressions, causal judgement, bracket completion, formal fallacies, multistep arithmetic, navigation, object counting, sports understanding, truth-teller puzzles and word sorting. Source indices are in the key. Some task formats have only two possible answers. The original questions and targets are sourced at revision `9ee07bd481feebf959a6b59d61ea57bdcf30964d`. [BIG-Bench Hard data](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh) · [Suzgun et al.](https://arxiv.org/abs/2210.09261) · [BIG-Bench](https://arxiv.org/abs/2206.04615)

The final 440 question hashes have zero exact normalized matches among 2,676 distinct historical prompts checked from V23 teacher traces, archived math train and development data, MATH-500, the previous fresh math set and V27 cohorts. The hash collapses whitespace and ignores letter case. This check measures exact reuse of prompts in the specified files. Fresh instances share templates. The public sample can overlap pretraining.

The question file contains IDs, text, answer format and shard indices. The generator reads that file after verifying digests. The scorer reads the separate key after both workers write completion records. Each RTX 3090 handles half of each family and all conditions for each assigned question. Worker order was varied across the two cards. [Input construction](prepare.py) · [Task generators](tasks.py)

## Prompts and generation

Both prompts require an exact value on a final line beginning with `Final answer: ` and specify the answer form. The standard prompt asks for a concise derivation. The structured prompt requests explicit state tracking, one update at a time, elimination of inconsistent possibilities and an independent check. The text is the same across families except for the answer form. No examples, calculator, answer verifier or external tool enter inference. [Prompt text and model settings](design.py)

The student uses native BF16 weights, greedy decoding or seeded sampling, a 4,096-token context and a 2,048-token output cap on every call. The chat template switches the special thinking mode off. The model can write working in its response. The two extra samples use temperature 0.7 and top-p 0.95. For a given question and sample index, the two prompts share an RNG seed derived from their common question ID. Within each condition vLLM batches requests by prompt size. Prefix caching is off. Each worker repeats a development question after adapter removal and checks it against the initial frozen response.

The scorer reads the last answer line, normalizes the registered form and uses exact match. It accepts conventional wrappers and separators without searching the derivation for a matching value. The strict check additionally requires the final-line prefix. A generation cap or missing answer counts as wrong. Voting uses a plurality of valid normalized answers, with ties settled by the earliest valid answer among greedy, sample one and sample two. Thus voting can spend up to 6,144 generated tokens across three calls. The early-stop and first-parseable analyses use the same saved outputs and were added after the primary analysis. [Answer extraction](grade.py) · [Voting and token replay](consensus.py)

## V21 and the matched V23 arms

V28 reused the frozen BF16 base, the V21 solver-step adapter and three V23 adapter files. V23 trained a bounded residual at 64 selected MLP output coordinates at each of student layers 25 and 31. Its original source was Qwen4-35B-A3B in FP8. The V23 scan selected 64 coordinates per teacher layer from layers 33 and 38. It fitted a ridge projection on 48 discovery pairs and tested the projected update on 64 separate confirmation pairs. Each coordinate combines outputs from many intermediate MLP units.

| Arm | V21 parent | Training of the V23 adapter |
| --- | --- | --- |
| Frozen 9B with structured prompt | — | — |
| V21 | Yes | — |
| V23 traces | Yes | Same supervised reasoning traces and retention term |
| V23 shuffled | Yes | Same traces and activation objective, with donor activations drawn from other questions |
| V23 aligned | Yes | Same traces and activation objective, with donor activations from the corresponding question |

V23 used 235 accepted trajectories from 1,000 attempted math questions. The three adapters share initialization, the selected coordinates, trace order, two epochs and AdamW with learning rate 0.00065. The auxiliary activation objective has weight 0.65 in the shuffled and aligned arms. The trace arm has auxiliary weight zero. Retention KL to V21 has weight 3. The hook bounds the applied update's RMS to 8% of the unmodified MLP output RMS and applies it at the endpoint of the current prefix. The checkpoint files and training receipt record the exact arms and channel indices. [Protocol](run/protocol.json) · [Inference hook](reference/math_student_worker.py)

The original teacher and student damage and rescue checks missed their respective causal thresholds. The teacher's maximum unmodified replay drift was 3.375 logits, above even the largest mean rescue estimate. The mapped student's damage advantage over its magnitude-matched control was −0.001 logits, with a 95% interval from −0.0176 to +0.0166. The causal gates remained closed during V28. [Archived effect estimates](run/probe/reference.json)

## Comparisons and decision rules

The eight contrasts are structured versus standard with one attempt, structured versus standard with three attempts, each vote versus its own greedy attempt, and aligned V23 versus frozen structured 9B, V21, traces-only V23 and shuffled V23. All pairs use identical questions. Each test counts wins (the candidate alone correct) and losses (the reference alone correct). The net gain is 100 times wins minus losses, divided by the number of matched questions. The exact one-sided binomial tail tests whether a discordant pair is as likely to be a win as a loss. Twenty thousand paired bootstraps resample questions within each fixed family to give pointwise 95% intervals.

A fresh-panel comparison needs a gain of at least five points, gains in at least four of six families, positive strict-format and jointly parseable effects, and a Holm-adjusted one-sided *p* of 0.05 or less across the eight tests. Replication also requires positive strict and jointly parseable effects and gains in at least four of ten public families. The joint *p*-value for each comparison is the larger of its two panel *p*-values. Holm correction is applied to all eight joint *p*-values. Neither panel is pooled into the other. A neuronal-transfer claim also needs both prior causal gates and all four aligned comparisons to clear replication. [Decision code](evaluate.py)

## Supplementary activation replay

The 64 historical confirmation pairs cover discriminants, remainders, counting and area. Each side of a pair is presented with the reference prefix ending immediately before the two expected next tokens diverge. The correct token changes across the pair. For a fixed order of the two tokens, let `m_A` and `m_B` be their logit differences on each side. The signed preference for the correct answer is `(m_A - m_B) / 2`. The second measure averages the cosine between the difference of the applied adapter residuals and the difference of projected teacher targets across the two layers.

A paired stratified bootstrap compares alignment and signed margin against each of traces and shuffled. The diagnostic requires a positive one-sided Bonferroni-adjusted lower bound for all four contrasts and close agreement with the archived V21 baseline. The baseline check requires correlation of at least 0.98 over the 128 recorded margins, with at most six preference changes including ties.

The CPU replay streams the original model one layer at a time. Linear products use FP32 accumulation and cast their outputs to BF16. The comparison checks stored numerical agreement and reports differences from archived GPU margins. These previously tested forced prefixes measure a narrow diagnostic on cases separate from the 440 open-answer items. [Worker and layer inputs](probe_worker.py) · [Analysis](probe_score.py) · [Probe results](PROBE.md)

## Limits of the study

The 240 fresh questions cover six synthetic families. The 200 public questions sample ten tasks, several with high frozen-model accuracy. The study cannot bound broad capability retention or the effect on unsampled families. The V23 checkpoint comparison uses a single archived fit per arm. The main confidence intervals describe uncertainty across questions within the sampled families. Better voting results include extra inference and more chances to finish. The aligned checkpoint results provide insufficient support for teacher-specific improvement under the registered criteria.
