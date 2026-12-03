# V5 statistical and scoring audit

Audit date: 4 December 2026 (Pacific/Auckland). This is a retrospective CPU audit of the retained experiment artifacts. It performs no inference, retraining, parameter modification, or additional model selection.

## Reproducible entry point and evidence

Run:

```bash
python audit_v5.py --source /path/to/v5-source --out /path/to/derived
```

The aliases `--source-dir` and `--output-dir` are also accepted. Python 3.10+ and NumPy are required. The script executes only the inspected `norm` function extracted from `run_v5.py`, plus the standard-library-only secondary scorer in `source_v3/scoring.py`; it does not import PyTorch, Transformers, or the model-running script. It checks source input hashes and frozen report hashes before computing statistics. Optional `runs/v5_step*.npz` artifacts are inspected using `allow_pickle=False`.

The checked original artifacts are `training.json`, `validation.json`, `sealed_test.json`, `protocol.json`, `run_v5.py`, `source_v3/scoring.py`, and the optimization, frozen-selection, validation-results, final-results and final-report receipts in `runs/`. The resulting `derived/audit.json` records the source hashes, assertions, counts, uncertainty method, prompt-overlap analysis, patch checks, manual math review and limitations. CSVs retain all 780 inspected predictions, their prompts, accepted answer lists, scores, fact-level totals, control changes, strict failures and the manual math supplement.

## Integrity and recomputation

All **780 prediction rows** reproduce their retained strict and secondary scores: 360 validation rows (six model/checkpoint conditions times 60 questions) and 420 final rows (five model conditions times 84 questions). All recomputed grouped counts match the artifacts exactly. The protocol hashes of training, validation and final-test inputs match the retained bytes. The validation-result hash matches the frozen selection; the final-result hash matches the final report; the protocol and sealed-test hashes match the frozen selection. All validation/final gates and the selected step-350 candidate reproduce.

These checks establish internal consistency of the retained files. They do not independently establish historical run chronology, provide a third-party preregistration, verify every reference fact against external sources, or reproduce GPU inference.

## Main final results

All model conditions below use the same 54 edited-fact questions and the same 30 preservation controls.

| Condition | Edited questions | English | Spanish | Controls | Generic perplexity | Facts correct on all three phrasings |
|---|---:|---:|---:|---:|---:|---:|
| Original student | 8/54 (14.81%) | 6/36 | 2/18 | 14/30 | 16.804796 | 1/18 |
| V3 | 24/54 (44.44%) | 22/36 | 2/18 | 14/30 | 17.426008 | 2/18 |
| V4 | 32/54 (59.26%) | 26/36 | 6/18 | 13/30 | 17.380435 | 3/18 |
| V5 | 53/54 (98.15%) | 36/36 | 17/18 | 15/30 | 17.051896 | 17/18 |
| Teacher 4B | 42/54 (77.78%) | 31/36 | 11/18 | 28/30 | 8.995530 | 10/18 |

V5 gives 45 corrected edited-question outputs and no newly failed edited-question outputs relative to the base student. Corresponding gains/losses are 29/0 versus V3, 21/0 versus V4, and 12/1 versus the teacher. These are paired comparisons of the stored deterministic outputs, not estimates of performance across repeated inference samples.

The only V5 edited-fact failure is `cf2_09682/4`, the Spanish Khalji-dynasty capital prompt. The output is `Bagdad`; accepted answers are `Delhi`, `Siri`, `Kilokhari`, `Kilokhri`, `Kilokari`, and `Kilokheri`. This is an incorrect association under the frozen answer list, rather than a punctuation or answer-format mismatch. Both English phrasings for that fact pass. The other 17 facts pass all three phrasings. All 18 facts have at least one passing V5 phrasing, compared with five for base, 15 for V3, 16 for V4 and 18 for the teacher.

The selected facts cover three relation families (birthplace, deathplace and capital), include a fictional character and historical polities, and use relation-shared prompt templates. The provided `fact_scores.csv` gives the subject, relation, trained English answer and all five conditions' scores out of three. These association labels are experimental metadata, not independent external verification of historical or geographic truth.

## Validation and selection

| Condition | Edited validation | Controls | Generic perplexity |
|---|---:|---:|---:|
| Base | 3/36 | 17/24 | 18.400418 |
| V3 | 15/36 | 17/24 | 19.115033 |
| V4 | 15/36 | 16/24 | 19.179650 |
| V5 step 100 | 30/36 | 17/24 | 18.763908 |
| V5 step 200 | 36/36 | 17/24 | 18.707960 |
| V5 step 350 | 36/36 | 18/24 | 18.706806 |

All three candidates pass the recorded validation gates. Step 350 is selected because its edited recall ties step 200 and its strict control score is higher. Perplexity is the following tiebreaker, so the tiny difference between steps 200 and 350 in perplexity is not what decides the selected checkpoint.

The one validation control loss relative to V3 is `val_ctrl_11`: `Carbon dioxide` becomes `Carbon dioxide (CO₂)` for the principal gas in Mars's atmosphere. This is a formatting failure under the exact-answer metric, not evidence of loss of that chemical fact. Two gains relative to V3 are the chemical-formula response changing from `$CO_2$` to `CO₂`, and a sequence question changing from an incomplete explanation to `162`. Thus preservation scores partly measure conformance to the requested answer format.

## Data split and overlap

There are 378 fact-training prompts, exactly 21 per selected association: 288 English and 90 Spanish, or 16 English and five Spanish prompts per fact. The retained training set also contains 146 QA preservation anchors and 64 raw-text paragraphs. Validation contains 36 edited questions (18 English, 18 Spanish) plus 24 controls. Final evaluation contains 54 edited questions (36 English, 18 Spanish) plus 30 controls.

All pairwise prompt intersections among fact training, QA anchors, validation and final test are empty under each of three checks:

1. Exact string equality.
2. Unicode NFKC, case folding and whitespace normalization.
3. The same normalization followed by punctuation removal and alphanumeric-token joining.

The **same 18 fact IDs appear in training, validation and final test**. The held-out unit is the prompt wording, not the association or entity. Old versions' evaluation wordings are intentionally reused as V5 development data. Empty exact intersections do not establish semantic independence: for example, the final stack/LIFO control restates an anchored QA concept, and several numerical controls use closely related templates with different values. A fact-cluster bootstrap also cannot account for uncertainty in the small shared template set or language composition.

## Paired preservation and scoring sensitivity

V5 retains **all 14 controls that the original base answers correctly**, gains one (`len(set([2,2,3,4]))`, output `4` becomes `3`), and shares 15 failures with the base. Relative to V3 it retains 13 correct controls, gains two, loses one and shares 14 failures. The V3-relative loss is `test_ctrl_15`, western South America's bordering ocean: V3 answers `Pacific`; V5 answers `Atlantic Ocean`, which is also the base's answer. The two gains relative to V3 restore the base's original responses for oxygen and tendon. One of these V3 failures was a LaTeX chemical-notation mismatch (`$O_2$`), while the tendon failure (`bone`) was substantive.

The correct conclusion is that V5 passes the defined limited preservation gate and has no strict losses versus the base on these 30 controls. It does not establish general absence of regressions, retention of the teacher's knowledge, or equivalence across a broad task distribution. The teacher's 28/30 strict controls remain substantially stronger than V5's 15/30.

### Manual inspection of the six math controls

`math_control_review.csv` gives exact raw base, V5 and teacher answers, accepted answers and a transparent manual annotation for every math item. Base and V5 outputs are byte-identical on all six items. Their primary strict scores stay **0/6**.

| Item | Base and V5 raw answer | Content observation | Teacher raw answer |
|---|---|---|---|
| 19 × 6 | `19 × 6 = 114` | Correct numeric result in an extra expression | `114` |
| 128 ÷ 16 | `16` | Incorrect numeric answer | `8` |
| 25 percent of 84 | `25 percent of 84 is 21.` | Correct numeric result in an explanatory sentence | `21` |
| Solve 3x − 4 = 11 | `3x - 4 = 11\nAdd 4 to both sides:\n3x = 15\nDivide by 3:` | Correct intermediate steps, incomplete solution; final answer absent | `3` |
| Next term after 4, 12, 36, 108 | `144` | Incorrect numeric answer | `324` |
| 89 mod 7 | `6` | Incorrect numeric answer | `5` |

The correct algebra answer is `5`, so the teacher's `3` also fails. The incomplete base/V5 solution is consistent with the configured 32-token cap, but the retained decoded string alone does not prove that generation terminated specifically because it hit that cap. None of these six raw math answers uses LaTeX; LaTeX sensitivity is directly visible in the chemical-formula controls instead. Do not describe strict 0/6 as an absence of any arithmetic knowledge: two responses explicitly contain the correct numeric result. Conversely, these two inspected answers do not justify changing the frozen primary score or claiming broader arithmetic competence.

## Descriptive uncertainty over fact clusters

The script uses 100,000 nonparametric bootstrap draws of 18 fact clusters with replacement (NumPy PCG64, seed 20261204). Every sampled fact carries its three fixed prompt outcomes, and the same sampled clusters are used for all compared models. The reported intervals are two-sided 95% percentile intervals using linear quantiles.

| Statistic | Observed | Bootstrap percentile interval |
|---|---:|---:|
| V5 edited accuracy | 98.15% | 94.44% to 100.00% |
| V5 minus base | +83.33 percentage points | +68.52 to +96.30 |
| V5 minus V3 | +53.70 percentage points | +40.74 to +66.67 |
| V5 minus V4 | +38.89 percentage points | +25.93 to +51.85 |
| V5 minus teacher | +20.37 percentage points | +7.41 to +35.19 |

These describe sensitivity to reweighting the chosen associations. They do **not** provide confidence bounds for randomly sampled model knowledge, genuinely unseen facts, new prompt templates, future runs, new training seeds or teacher-to-student transfer in general. There are only 18 deliberately selected associations and one optimization run. Selection across earlier experiments is not undone by resampling. Treating all 54 phrasings as independent Bernoulli trials would ignore the within-fact grouping; the cluster treatment is more appropriate for this limited descriptive analysis, but still does not solve selection or external-validity problems.

For completeness, the JSON includes exact two-sided paired sign tests on per-fact correctness differences. They are explicitly exploratory, unadjusted, and conditional on the selected associations. Relative to base, 17 fact clusters improve and one ties; versus V3, 16 improve and two tie; versus V4, 15 improve and three tie; versus teacher, eight improve, one regresses and nine tie. Recommend keeping the main paper focused on counts, paired changes and descriptive cluster intervals, rather than using these p-values as confirmatory evidence.

## Perplexity and patch checks

Final generic perplexity uses 32 retained paragraphs and 4,911 next-token targets in every condition. V5/base is 1.014704094, or a **1.4704% perplexity increase**; the corresponding increase in mean negative log-likelihood is 0.0145970 nats per token. Validation uses 32 paragraphs and 4,392 targets. No paragraph-level loss vector is retained in these V5 result artifacts, so a document bootstrap, standard error or confidence interval for the perplexity difference cannot be reconstructed from them. The 5% threshold is the experiment's gate, not a general guarantee of quality preservation.

All three retained NPZ candidates match their optimization-receipt SHA-256 values. Each contains 54 unique unit indices, unchanged across steps, within the expected 3,584-unit MLP width. Gate and up matrices are 54×1,024; down columns are 1,024×54. All numeric values are finite; the stored float32 weight values are exactly representable in BF16. The selected-coordinate parameter capacity is 165,888 scalar slots. The reported 165,790 actually changed entries at step 350 is explicitly a receipt claim in this CPU audit: the original full base projection tensors were not supplied, so that subtraction count is not independently recomputed here.

## Suggested figures for the manuscript

1. A grouped count/accuracy figure across the five models, showing edited questions and preservation controls separately with denominators directly labeled. If cluster intervals appear, place them only on edited-fact accuracy and label their descriptive conditional interpretation.
2. An 18-row fact table or heat map using `fact_scores.csv`, with scores out of three and numeric annotations, to make the real effective sample structure explicit. Use a color-blind-friendly palette and never rely on color alone.
3. A compact validation checkpoint curve or table for edited recall and preservation, at steps 100, 200 and 350. Show that recall already saturates at step 200; the selection at step 350 is decided by the recorded preservation metric.

The question-level predictions and math-review table are appropriate supplementary evidence. Avoid a headline chart that compares V5's narrow 53/54 directly with general benchmark scores, or one that implies the teacher is globally weaker than the edited student.
