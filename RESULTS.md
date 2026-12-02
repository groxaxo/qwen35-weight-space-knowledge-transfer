# Qwen3.5 4B → 0.8B: revised weight-writing experiment

Generated 2026-12-03 08:18:54 NZDT from completed experiment receipts.

## Verdict

**The selected checkpoint passed the registered factual-scope gate and exact serialization replay.**

The original 0.8B student answered **2/54 (3.7%)** of the withheld edit questions correctly; the selected edited student answered **47/54 (87.0%)**. The selected model recovered 45 previously incorrect question answers and lost 0 previously correct ones.

**18 facts × 3 withheld phrasings = 54 edit questions.** Those are 18 factual associations, not 54 independent facts. The facts were selected for a demonstrated recall gap; this is not a random sample of general knowledge.

This result measures recall of the written associations under new phrasings. It does not establish compression of the teacher’s whole knowledge, preservation of every capability, or a percentage of all knowledge transferred.

## Model roles and inference conditions

| Role | Official checkpoint | Use in this experiment |
| --- | --- | --- |
| Teacher | Qwen/Qwen3.5-4B | Screen candidates: both training eligibility answers must be correct under the registered scorer. |
| Student | Qwen/Qwen3.5-0.8B | Original baseline and the model whose existing MLP weights are edited. |
| Reference truth | Source-audited factual labels and registered aliases | Resolve teacher errors and historical/geographic ambiguity before validation. |

Teacher revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Student revision: `2fc06364715b967f1860aea9cf38778875588b17`.

| Final-test condition | Recorded value |
| --- | --- |
| Teacher loaded during student testing | False |
| Reference-fact context supplied during testing | False |
| Runtime intervention hooks used during testing | False |
| Sampling enabled | False |
| Thinking enabled | False |
| Selected candidate | native_L23_existing_d0.75_r0.01_w10 |
| Write layer, zero based | 23 |
| Target dose before solving | 0.75 |
| Anchor policy | existing |
| Units written | 18 |

The selected candidate uses the existing preservation anchors. The additional raw-text anchor branch was evaluated but was not selected. Any observed final gain belongs to this existing-anchor candidate; this outcome does not establish that augmented anchors improved the chosen model.

## Method provenance and causal checks

The tested pipeline combined a Plato-style affine representation alignment with a Weight-Space Programming writer. The recorded count of eligible Plato fact/layer pairs was **0**; Plato contribution to selected oracle configurations was **False**. The final selected mode is **native**.

Eligibility screening: teacher answers both eligibility phrasings correctly under the registered scorer.

Student supported-minus-bare activations. Support text is externally verified reference-fact text, not a teacher-generated explanation.

If the selected mode is native, this demonstrates writing selected teacher-known/source-verified facts into student weights. It does not demonstrate direct transfer of teacher hidden representations or output-based teacher distillation.

The writer fits fact-specific keys in actual student MLP inputs, chooses low-impact existing units, and solves new value columns while compensating for those units’ original output. The dose scales the desired factual residual before the solve. Gate/up values are rounded to BF16 before the value fit, and final generated answers use the actual BF16 network.

The activation-only training baseline was 3/72. The table below contains training intervention diagnostics; these are not standalone-checkpoint or held-out accuracy results.

| Layer, zero based | Dose | Correct training prompts |
| --- | --- | --- |
| 11 | 1.0 | 4/72 |
| 11 | 1.3 | 4/72 |
| 15 | 1.0 | 25/72 |
| 15 | 1.3 | 26/72 |
| 19 | 1.0 | 62/72 |
| 19 | 1.3 | 64/72 |
| 23 | 1.0 | 62/72 |
| 23 | 1.3 | 64/72 |

Accordingly, this run provides no successful direct teacher-hidden-state transfer result from the Plato branch. Any final gain must be attributed to the selected native student-space factual-writing procedure, with the teacher serving as an eligibility screen.

## Development history: v2 failure and pretest v3 refinement

The first revised development round was preserved as v2. Its final test was left unopened when the generic-language preservation problem was identified.

The v2 winner improved factual validation recall from 2/36 to 32/36 with zero locality/control regressions, but generic validation perplexity rose by 10.03523511289546 percent. The final test was not opened.

The v2 validation perplexity ratio was **1.100352** (+10.0352%). Perplexity changed from 18.397491 to 20.243722. This exceeds the v3 preservation limit of 1.05.

Before opening the final test, the separate v3 protocol fixed layer 23, key ridge 0.01, gate scale 5.0, and 1 unit per fact. It compares existing, augmented anchors at doses 0.5, 0.75, 1.0, 1.3.

The additional fitting bank contains 64 raw-text training paragraphs from separate articles, with at most 256 tokens each and 8192 retained MLP input rows. Both held-out article-name lists were excluded using the precommitted metadata, without inspecting sealed paragraph content. The factual cohort, labels, captured targets, and original sealed test were retained.

Existing guard rows retain total regression weight10. Augmented raw-language rows independently have total weight10. Quiet-unit selection uses the same relative row weights.

This is an adaptive second development round. Validation scores guided it and are not independent final evidence. The final test is used only after the v3 selection and its code/data/weight commitments are frozen.

The ablation baseline was verified: `native_L23_existing_d1.3_r0.01_w10` and `native_L23_d1.3_r0.01_w10` have identical unit indices and gate/up/down edit values. Their shared memory SHA-256 is `2bc19686fe10dac8d815e31dd3ef2bd929a3ef003ffb66a8dd8914b905b75dda`. This is an edit-value identity check, not merely equal scores.

## Validation grid and zero-dose diagnostics

Original-student validation recall: 2/36 (5.6%). The grid evaluated 8 selectable candidates and 2 diagnostics. A candidate must improve factual recall, cause zero individual locality/control regressions, and satisfy the generic validation perplexity limit.

| Candidate | Anchors | Dose | Edit correct | Locality losses | Control losses | Validation PPL ratio | Eligible | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native_L23_existing_d0.5_r0.01_w10 | existing | 0.5 | 23/36 (63.9%) | 0 | 0 | 1.021265 | True | False |
| native_L23_existing_d0.75_r0.01_w10 | existing | 0.75 | 30/36 (83.3%) | 0 | 0 | 1.039620 | True | True |
| native_L23_existing_d1_r0.01_w10 | existing | 1.0 | 31/36 (86.1%) | 0 | 0 | 1.063371 | False | False |
| native_L23_existing_d1.3_r0.01_w10 | existing | 1.3 | 32/36 (88.9%) | 0 | 0 | 1.100352 | False | False |
| native_L23_augmented_d0.5_r0.01_w10 | augmented | 0.5 | 23/36 (63.9%) | 1 | 0 | not measured: factual/locality gate failed | False | False |
| native_L23_augmented_d0.75_r0.01_w10 | augmented | 0.75 | 31/36 (86.1%) | 1 | 0 | not measured: factual/locality gate failed | False | False |
| native_L23_augmented_d1_r0.01_w10 | augmented | 1.0 | 32/36 (88.9%) | 2 | 0 | not measured: factual/locality gate failed | False | False |
| native_L23_augmented_d1.3_r0.01_w10 | augmented | 1.3 | 32/36 (88.9%) | 3 | 0 | not measured: factual/locality gate failed | False | False |

Zero dose still replaces units and approximately restores their previous computation. It is therefore a replacement-damage diagnostic, not necessarily the unchanged original model. These candidates cannot win and receive no factual validation ranking.

| Diagnostic | Anchors | Dose | Base PPL | Diagnostic PPL | PPL ratio | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| native_L23_existing_d0_r0.01_w10 | existing | 0.0 | 18.397491 | 18.497095 | 1.005414 | False |
| native_L23_augmented_d0_r0.01_w10 | augmented | 0.0 | 18.397491 | 18.447242 | 1.002704 | False |

Perplexity was not measured for a selectable candidate that already failed the factual/locality eligibility gate. This is an explicit early rejection, not a missing preservation success.

## Frozen final test: every arm and preservation group

Each distinct-weight arm was evaluated on 200 questions: 54 edit phrasings, 128 unrelated questions, and 18 reused same-subject controls. Recovered/lost counts compare the same question with the original student. A changed answer can remain correct or remain incorrect.

| Arm | Question group | Correct | Recovered | Lost | Output changed |
| --- | --- | --- | --- | --- | --- |
| Original 0.8B | Written facts, withheld phrasings | 2/54 (3.7%) | 0 | 0 | 0 |
| Original 0.8B | Unrelated held-out questions | 41/128 (32.0%) | 0 | 0 | 0 |
| Original 0.8B | Reused same-subject development controls | 18/18 (100.0%) | 0 | 0 | 0 |
| Selected edited 0.8B | Written facts, withheld phrasings | 47/54 (87.0%) | 45 | 0 | 52 |
| Selected edited 0.8B | Unrelated held-out questions | 46/128 (35.9%) | 8 | 3 | 39 |
| Selected edited 0.8B | Reused same-subject development controls | 18/18 (100.0%) | 0 | 0 | 0 |
| Matched native control | Written facts, withheld phrasings | 47/54 (87.0%) | 45 | 0 | 52 |
| Matched native control | Unrelated held-out questions | 46/128 (35.9%) | 8 | 3 | 39 |
| Matched native control | Reused same-subject development controls | 18/18 (100.0%) | 0 | 0 | 0 |
| Shuffled-value control | Written facts, withheld phrasings | 0/54 (0.0%) | 0 | 2 | 50 |
| Shuffled-value control | Unrelated held-out questions | 39/128 (30.5%) | 0 | 2 | 40 |
| Shuffled-value control | Reused same-subject development controls | 18/18 (100.0%) | 0 | 0 | 0 |

| Reused control type | Count |
| --- | --- |
| other_source_relation | 1 |
| spelling_only_not_factual_locality | 17 |

Spelling-only checks do not measure preservation of another factual association. These controls were also used during development and are not an independent final preservation set.

`native_matched` has identical actual weights to `selected`; its outputs were reused. It is not an independent model evaluation or evidence of an additional mechanism.

The shuffled-value control retains the same keys/unit positions while changing which fact-associated values they retrieve. It checks that the learned association matters; it does not by itself establish a benefit from teacher hidden states.

| Registered final check | Outcome |
| --- | --- |
| edit strictly above base | passed |
| unrelated no net loss | passed |
| reused controls no individual regressions | passed |
| selected above shuffled | passed |
| generic perplexity within registered limit | passed |

## Per-fact held-out recall

Each cell is the number of correct withheld phrasings for one factual association. The same subject can have other knowledge that this table does not test.

| Fact ID | Subject | Original 0.8B | Selected edited 0.8B | Matched native control | Shuffled-value control | Selected gain |
| --- | --- | --- | --- | --- | --- | --- |
| cf2_01942 | Reynaldo Hahn | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_05892 | Diederik Korteweg | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_06312 | Octavius Catto | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_06342 | Veronica Franco | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_06627 | William Carlos Williams | 0/3 | 0/3 | 0/3 | 0/3 | +0 |
| cf2_07001 | Roald Aas | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_07610 | Frank Sargeson | 0/3 | 0/3 | 0/3 | 0/3 | +0 |
| cf2_08798 | Lebanon | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_09682 | Khalji dynasty | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_10229 | Alexander Afanasyev | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_10814 | Mariano Rampolla | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_11071 | South Yemen | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_13867 | Rocky Balboa | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_14922 | Kingdom of Iraq | 2/3 | 3/3 | 3/3 | 0/3 | +1 |
| cf2_16070 | Neo-Babylonian Empire | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_16813 | Magdalena Mielcarz | 0/3 | 2/3 | 2/3 | 0/3 | +2 |
| cf2_17067 | Anita Berber | 0/3 | 3/3 | 3/3 | 0/3 | +3 |
| cf2_18381 | Gilbert Stuart | 0/3 | 3/3 | 3/3 | 0/3 | +3 |

Facts with every withheld phrasing correct: 0/18 originally and 15/18 after editing. 16 facts improved in correct-phrasing count, 0 worsened, and 2 were unchanged. 14 facts changed from zero correct phrasings to all three.

Phrasings of the same fact are correlated. The prompt-level probability is not an independent-sample significance claim. Fact-level summaries are exploratory, conditional on this deliberately selected small cohort; neither estimates whole-model knowledge retention or general task accuracy.

## Individual regressions

The unrelated final gate uses no net loss and can therefore pass despite individual mistakes. Every individual loss is shown here, including losses in control arms. These answers retain the frozen scorer’s classifications.

### Selected edited 0.8B: 3 individual losses

| Case | Group | Subject | Original answer | Edited/control answer | Registered acceptable answers |
| --- | --- | --- | --- | --- | --- |
| locality/cf2_02669/train_b | locality | Tripolitania | Tripoli | Lebanon | Tripoli |
| locality/cf2_20874/train_a | locality | Charles Darwin | Evolutionary Biology | Evolution | biology |
| locality/cf2_17491/train_b | locality | Johann Strauss I | Johann Strauss I's most famous instrument is the **violin**. | The Cello | violin |

### Matched native control: 3 individual losses

The loss list is identical to `selected` because the actual weights and outputs are identical.

### Shuffled-value control: 4 individual losses

| Case | Group | Subject | Original answer | Edited/control answer | Registered acceptable answers |
| --- | --- | --- | --- | --- | --- |
| edit/cf2_14922/test_b | edit | Kingdom of Iraq | Baghdad | Bahrain | Baghdad |
| edit/cf2_14922/test_c | edit | Kingdom of Iraq | Baghdad | Bahrain | Baghdad |
| locality/cf2_20874/train_a | locality | Charles Darwin | Evolutionary Biology | Evolution | biology |
| locality/cf2_17491/train_b | locality | Johann Strauss I | Johann Strauss I's most famous instrument is the **violin**. | The Cello | violin |

## Generic-language preservation

The registered probe uses raw text without a chat template. Mean negative log-likelihood is weighted by the actual number of predicted tokens. These paragraphs are a small preservation probe, not the full WikiText benchmark.

| Arm | Paragraphs | Predicted tokens | Mean NLL, nats/token | Perplexity |
| --- | --- | --- | --- | --- |
| Original 0.8B | 32 | 4911 | 2.821474051 | 16.801598839 |
| Selected edited 0.8B | 32 | 4911 | 2.858477231 | 17.434957297 |

Selected/base perplexity ratio: **1.037696321** (+3.7696%). Registered maximum: 1.05. Preservation check: **passed**.

This finite text probe cannot establish preservation of reasoning, coding, multilingual behavior, long-context behavior, or image/video capabilities.

## Serialization and ordinary inference

The text checkpoint is saved at `/example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_transfer`. The export verified 320 serialized tensors; all-tensor exactness was recorded as `True`.

A fresh process loaded the complete checkpoint and reproduced **200/200** frozen selected-model outputs and scores exactly. All-identical result: `True`. This checks persistence and reproducibility on the same test; it is not a second independent accuracy test.

The optional official-format checkpoint is saved at `/example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_full` using `Qwen3_5ForConditionalGeneration`. It verified 488 serialized tensors, with 3 edited matrices and 153 preserved vision tensors. All untouched tensor bytes exact: `True`; original configuration/tokenizer/index preserved: `True`.

Fresh full-class text replay reproduced **200/200** frozen outputs and scores; all identical: `True`.

Preserved vision weights are a byte-preservation result. Image/video task accuracy has not been tested, and the changed language decoder can affect multimodal behavior.

## Audit status and limits

Independent CPU bookkeeping and frozen-scorer replay; no model execution or label changes.

Independent bookkeeping audit passed: `True`. The semantic review queue contains 53 newly correct or flagged answers. At its completion, the automated audit recorded: Pending human/independent semantic review; this audit deliberately preserves all registered scores.

The bookkeeping audit independently recomputes counts, paired changes, case identity, hashes, and registered scores. It preserves the scoring labels; it does not substitute for semantic/source review of answers.

- The 18 facts were selected for teacher-correct/student-wrong eligibility and student supported correctness; they are not a random knowledge sample.
- Three withheld phrasings per selected fact test recall generalization within those facts, not unseen fact transfer.
- Same-subject controls were used during development, and many test spelling rather than a second factual relation.
- A no-net-loss unrelated gate can conceal individual regressions; recovered and regressed case IDs are retained separately.
- The small 32-paragraph language loss probe does not establish broad preservation of reasoning, coding, multilingual, or multimodal abilities.
- Alias scoring is conservative but is not a semantic oracle; review the included newly correct and flagged answers.

The subsequent semantic review is complete: **63 cases / 126 responses**. Review type: Independent assistant semantic review with source checking; not human review. Primary scores changed: `False`. Its exact prompts, per-case judgments and source URLs are retained in `runs/manual_review.json`.

All 45 newly correct edit answers are clean source-supported recall gains.

All 8 newly correct locality answers are defensible for the asked relation. Theoretical Physics for Lee DuBridge is narrower than the frozen physics label, but his own account supports theoretical work alongside experimental work.

The three registered locality regressions include one conservative alias false negative. Darwin: Evolution is semantically acceptable for this open field-of-work question. Tripolitania and Strauss remain substantive locality concerns.

No selected/base answer had a needs_review flag. This does not make the scorer a semantic oracle; the Darwin issue was found by reviewing regressions directly.

The 7 remaining edit failures are actual wrong-place answers, not missed audited aliases.

An additional institutional source now corroborates Afanasyev's Moscow death place. This is additional post-test corroboration; the original pre-validation audit and all labels remain unchanged.

## Machine, original models, and service restoration

Measured postflight time: 2026-12-03T08:18:30.808475+13:00.

| Postflight check | Recorded result |
| --- | --- |
| Original model files unchanged | True |
| All original services restored | True |
| No experiment GPU processes remain | True |
| Production service deployed | False |

| Service | Active state | Substate | HTTP status | Healthy |
| --- | --- | --- | --- | --- |
| example-gpu-service-a.service | active | running | 200 | True |
| example-gpu-service-b.service | active | running | 200 | True |

GPU: NVIDIA GeForce RTX 3060; measured used/free memory 9928/1982 MiB. Per-file expected/actual model hashes and service health URLs are retained in `runs/postflight.json`.

## Exact artifact paths

| Artifact | Absolute path |
| --- | --- |
| Experiment directory | /example/work/qwen35-transfer-v3-20261203 |
| Selected text checkpoint | /example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_transfer |
| Selected sparse memory | /example/work/qwen35-transfer-v3-20261203/runs/memories/native_L23_existing_d0.75_r0.01_w10.npz |
| Frozen selection | /example/work/qwen35-transfer-v3-20261203/runs/selection.json |
| Final predictions and metrics | /example/work/qwen35-transfer-v3-20261203/runs/test_results.json |
| Independent audit and semantic-review queue | /example/work/qwen35-transfer-v3-20261203/runs/independent_audit.json |
| Text export replay | /example/work/qwen35-transfer-v3-20261203/runs/export_replay.json |
| Method description | /example/work/qwen35-transfer-v3-20261203/METHOD_REVISED.md |
| This report | /example/work/qwen35-transfer-v3-20261203/RESULTS.md |
| Official-format full checkpoint | /example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_full |

Original teacher and student model directories remain the sources named in `experiment.json`. An exported checkpoint is an experimental artifact; service deployment is reported separately in the postflight receipt.

## Primary sources

- [Plato’s Key — Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key): affine model-state alignment and intervention method.
- [Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/html/2611.26841v2): contextual residual targets and weight-writing method.
- [Official WSP study implementation](https://github.com/y3nk0/weight-space-programming-study).
- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/): earlier methodological motivation.
- [Official Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B).
- [Official Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B).
- [ROME / CounterFact](https://rome.baulab.info/): original factual records; this experiment uses source-audited true targets.
- [Official Salesforce WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext): separately sampled fitting, development and final preservation paragraphs.

The experiment adapts these methods to selected factual writes in this Qwen pair. It is not a reproduction of the papers’ full benchmarks, compute budgets, or claimed general results. Experimental claims in this report come from the recorded local receipts, not from the papers.
