# Independent V5 methods audit

Audit date: 4 December 2026 (Pacific/Auckland). This is a retrospective, source-and-receipt audit; no GPU experiment was rerun. Original V5 source files were read from `v5-source/`; historical public V3 evidence was read from `v5-publication/`. References below are relative to those roots unless stated otherwise. Original files were not modified.

## 1. Supported scientific interpretation

V5 is a sparse, supervised, final-MLP factual-recall editing experiment on the text backbone of Qwen3.5-0.8B. It initializes a set of existing SiLU-gated MLP units using a closed-form fact-keyed writer, then optimizes those units with answer-token cross-entropy and base-model preservation losses. It trains English and Spanish phrasings of the same eighteen, previously selected factual associations. A selected checkpoint obtains 53/54 strict short-answer matches on three new phrasings per association (two English and one Spanish). This is strong evidence of improved retrieval of the selected associations under the particular evaluation protocol.

It is not a direct transfer of teacher weights, teacher hidden states, teacher logits, coding expertise, general reasoning, or the teacher's complete knowledge. In V5, `load_model('teacher4b')` occurs only after all final student arms have been evaluated (`run_v5.py:297-303`). Neither `capture`, `logit_targets`, nor `train_sparse` takes a teacher input. The teacher's role is historical eligibility screening of the fact cohort and a final comparison arm. The gold strings are inherited externally audited labels, not newly generated teacher targets (`build_v5_data.py:10-19`).

The paper should call the result a **selected-cohort, bilingual factual editing pilot** or **sparse factual-recall refinement**. “Knowledge transfer” can be retained as the program's historical motivation, with an explicit description of the actual information path. “Gradient-free,” “neuron transplantation,” “zero-shot cross-lingual transfer,” and “SWE performance improvement” would be false descriptions of V5.

## 2. Model and editable parameterization

The imported student configuration records 24 text decoder layers, hidden width 1,024, MLP intermediate width 3,584, SiLU activation, RMSNorm epsilon 1e-6, vocabulary size 248,320, tied embeddings, and a 3:1 linear/full-attention pattern. Layer 23 is a full-attention block and is the final decoder block (`models/student08b/config.json`). V5 instantiates `Qwen3_5ForCausalLM`, thereby using the text model, in BF16 with eager attention. It freezes all loaded parameters and trains separate float32 replacement tensors (`run_v5.py:18-24,138-167`). Vision behavior is not evaluated.

The original V3 text-only loading receipt records 752,393,024 parameters (`v5-publication/runs/smoke_student.json`, and `runs/training_selection.json.runtime.parameter_count`). If using this denominator in the paper, identify it as the recorded text-backbone count, not the marketing 0.8B size or the larger multimodal checkpoint size. The actual V5 changed entries are about 0.022035% of that recorded text-backbone count. This count is not a V5 fresh-load measurement in the imported receipts.

The edited subset comprises 54 existing units, equivalent to 1.5067% of the final layer's 3,584 MLP units. The learned values are 54 x 1,024 gate-row values, 54 x 1,024 up-row values, and 1,024 x 54 down-column values: 165,888 trainable scalar positions. Of these, 165,790 differ from the original after BF16 serialization at the selected step. Report these as distinct quantities. The count is not 165,790 neurons.

Each fact has three initial key roles: English first-answer-token states, Spanish first-answer-token states, and answer-continuation/EOS states. The compiler receives `units_per_fact=1`, but its group identifier is a fact/role pair, so there are three groups per fact and 54 units in total (`run_v5.py:55-64,144-150`). During refinement all 54 units are jointly optimized; the implementation does not enforce a final one-unit/one-role interpretation. Therefore “three units allocated per fact” is accurate for initialization, whereas “each unit independently stores one fact” is unsupported.

## 3. Cohort, data construction, and dependence

The eighteen edit IDs are inherited from the V3 selection. The historical procedure selected facts on which the teacher answered both screening phrasings correctly, the student failed both, and the supported student answered four writing phrasings correctly; three ambiguous cases were excluded after a source audit. This is a deliberately enriched recall-gap cohort, not a random sample of factual knowledge (`v5-publication/runs/training_selection.json` and `METHOD_REVISED.md:15-23`).

V5 explicitly reuses old V3 train, validation, and test phrasings, the follow-up suite, and V4 validation/test phrasings as training/development material (`build_v5_data.py:25-33`). This is acceptable for an iterative development experiment when disclosed, but those prior held-out questions have ceased to be held out. The new V5 test should never be conflated with V3's original 47/54 result.

Observed V5 counts:

| Component | Count | Interpretation |
|---|---:|---|
| Factual associations | 18 | Same association cohort across all factual splits |
| Training factual prompts | 378 | 21 per fact; 16 English and 5 Spanish |
| English factual training prompts | 288 | Direct supervised English exposure |
| Spanish factual training prompts | 90 | Direct supervised Spanish exposure |
| QA preservation prompts | 146 | Deduplicated prior base-model continuations and locality prompts |
| Raw preservation paragraphs | 64 | Inherited generic fitting corpus |
| Supervised token states | 1,126 | All answer tokens plus EOS for each factual prompt |
| Preservation token states | 4,199 | Unequal prompt/paragraph contributions |
| Validation | 60 | 36 factual questions + 24 controls |
| Final test | 84 | 54 factual questions + 30 controls |

The three factual relations are birthplace, deathplace, and capital; all selected answers are place names. The builder deterministically generates five templated forms per association: two go to validation and three to test (`build_v5_data.py:48-73`). Thus factual questions are correlated both by association and by template. At minimum, statistical summaries should group by fact; even fact-level resampling does not establish population generalization because the cohort is selected and templates shared.

Exact prompt intersections between training/anchors and validation/test are asserted empty (`build_v5_data.py:129-134`) and verified in this audit. That is an exact-string check only. Near-paraphrase and semantic overlap are expected: the study intentionally tests the same facts. Some preservation controls also overlap semantically with anchors: test question “Which data structure removes the most recently inserted item first?” corresponds to training anchor “Which data structure follows last-in-first-out ordering?”, whose preserved continuation is “Stack”. This is not leakage of a test string, but it limits claims of completely independent preservation assessment.

## 4. Cached-state construction

For each factual training prompt, the code renders the student's native chat template with thinking disabled, appends the canonical answer tokens, and runs the unmodified model under teacher forcing. It captures the final block's normalized MLP input `x` and block output `h`. At positions from the last prompt token through the final answer token, targets are the next answer token followed by EOS (`run_v5.py:35-67`). It does not optimize only the first answer token.

Preservation rows include four uniformly spaced prompt positions per factual prompt (excluding the answer prediction position), positions from old QA prompts plus at most 24 continuation tokens, and at most 24 uniformly spaced states from each of 64 raw-text paragraphs truncated to 160 tokens (`run_v5.py:65-76`). QA continuations are the original student's previous outputs, truncated to 200 characters in the builder and then 24 tokens in capture (`build_v5_data.py:113-125`; `run_v5.py:69-75`). They can include incorrect answers; preservation is intentionally base-behavior preservation, not supervision with correct generic answers.

The recorded capture contains 1,126 supervised and 4,199 anchor states and takes 32.73 seconds (`runs/capture_receipt.json`). This is a capture duration, not total experiment wall time, training duration, memory measurement, or energy consumption.

Caching is especially defensible here because only the final block's MLP is edited: for a fixed teacher-forced token sequence, earlier-layer outputs and that MLP's own input do not depend on the replacement final-MLP parameters. There are no downstream decoder blocks. Nevertheless, free-running generation can diverge once an incorrect token is produced, and the sparse arithmetic below approximates full BF16 accumulation. The actual full-model generation stage is essential.

## 5. Initialization mathematics

Use row-vector notation. For selected units, define

`a(x; G,U) = SiLU(x G^T) elementwise-multiplied by (x U^T)`.

With down columns `V`, the selected contribution is `a(x;G,U) V^T`. The patched final hidden state is estimated as

`h_tilde = h_base + a(x;G_new,U_new) V_new^T - a(x;G_old,U_old) V_old^T`.

Subtracting the removed original contribution is necessary because these are replacements, not additive rows (`source_v3/keyed_memory.py:12-14,235-247`; `run_v5.py:155-166`).

The desired initialization shift is computed entirely from the student's final RMSNorm and vocabulary head. For target token y and strongest competing token c, the code seeks a local margin of 3.0. If final RMSNorm is `R(h)=a_norm*h/r`, `r=sqrt(mean(h^2)+epsilon)`, and `d=(W_y-W_c)*a_norm`, then the margin gradient is

`g = d/r - mean(d*h)*h/r^3`.

The linearized shift is `max(logit_c-logit_y+3,0) * g / ||g||^2`, with its norm capped at `0.45 ||h||`. This is a student-derived first-order initialization target, not an exact solution or a teacher activation (`run_v5.py:109-137`). The actual RMSNorm and vocabulary projection are used in subsequent loss evaluation.

The writer chooses 54 near-quiet existing units by ascending `mean_anchor |activation_j| * ||down_column_j||`, breaking ties stably (`source_v3/keyed_memory.py:212-221`). It solves a ridge regression from input states to one-hot fact/role labels, with zero key targets on anchors. Edit rows have total weight 1 and anchors total weight 12. The relative key ridge is 0.01; gate scale is 5.0; initial gate and up rows are equal and BF16 rounded. It then solves a value ridge (relative ridge 1e-6) against the desired residual shifts plus removed original contributions, including replacement compensation on anchors (`source_v3/keyed_memory.py:226-244`).

The recorded initial desired-shift relative error is 0.8268277, so the initial compiler does not closely realize the desired token-wise residual targets in aggregate. This does not invalidate later refinement, but it rules out implying the closed-form fit alone explains the final accuracy (`runs/optimization.json.initial_compiler`). V5 contains no full generation evaluation of this exact unrefined initialization.

The source code cites Skianis & Likas, arXiv:2611.26841v2, sections 5 and A.7, for the antecedent gated-unit construction (`source_v3/keyed_memory.py:1-10`). The parent literature reviewer should verify this citation independently. V5 is an adaptation plus gradient refinement, not a replication of the cited original benchmarks or compute budget.

## 6. Refinement objective and exact hyperparameters

For supervised token rows i and preservation rows j, V5 optimizes

`L = mean_i CE(p_theta(.|i), y_i) + 4 mean_j KL(p_base(.|j) || p_theta(.|j)) + 12 mean_j [||h_theta,j-h_base,j||^2 / max(||h_base,j||^2, 1024*1e-6)]`.

The last expression is the rowwise mean-square normalization as implemented; the equivalent dimension-scaled norm floor above preserves its exact meaning. The target direction of the KL is base-to-edited, confirmed by `F.kl_div(now_log, base_log, log_target=True)` (`run_v5.py:174-181`). The reference distribution and hidden state come from the unedited student, not the teacher.

| Setting | Verified value |
|---|---|
| Optimizer | AdamW; weight decay 0 |
| Gate and up learning rate | 0.00055 |
| Down learning rate | 0.004 |
| Supervised minibatch | 48 sampled token rows |
| Anchor minibatch | 48 sampled token rows |
| Steps | 350 |
| Candidate checkpoints | 100, 200, 350 |
| Gradient clipping | Global norm 4.0 over replacement tensors |
| Seed | 20261203 |
| Base/model compute | BF16; eager attention |
| Trainable storage | Float32 Parameters with BF16 casts during forward |
| Exported replacement values | BF16-rounded float32 arrays in NPZ |
| Float32 matmul policy | `high` |

Reference: `run_v5.py:138-200,256-258`.

Sampling is uniform over captured token rows. It is not balanced over facts, languages, prompts, or anchor families. Longer answers therefore contribute more rows, English has more first-token rows than Spanish, and long anchor continuations can receive more total probability. This is a limitation/implementation detail, not necessarily an error.

The “straight-through rounding” comment is reasonable shorthand for differentiating through dtype casts. Numerical equivalence is not guaranteed because selected contribution differences are accumulated in float32, whereas the actual full BF16 layer reduces all 3,584 units. The code explicitly acknowledges this (`run_v5.py:163-166`), and candidate scores are measured after real BF16 weight writes.

## 7. Validation selection and final gate

All student arms start from a restored copy of the same three base matrices; the relevant base hashes must match V4's imported original-student hashes. Each selected patch writes only the nominated gate rows, up rows, and down columns (`run_v5.py:92-107,267-275`). Candidate hashes are recorded at serialization and the chosen hash is checked before final evaluation.

Qualification requires strictly greater factual exact-match count than V3, preservation count at least V3's, no more than two individual previously correct V3 control losses, and generic-text perplexity no more than 1.05 times base. The gate is relative to V3 for QA behavior and relative to base for perplexity; do not rename it “no degradation against the base model” (`run_v5.py:236-244`).

Eligible checkpoints are ranked by factual matches, then preservation matches, then lower perplexity, then earlier step (`run_v5.py:280-285`). Step 100 scores 30/36 factual and 17/24 controls; step 200 scores 36/36 and 17/24; step 350 scores 36/36 and 18/24. Thus step 350 wins primarily on the preservation-count tiebreak, not an improvement over step 200 in factual validation recall. Its slightly lower perplexity is a subsequent tiebreak. All three candidates pass the gate.

`frozen_selection.json` is written before `main` loads V5's final test questions (`run_v5.py:286-297`). The exact source protocol, sealed test, and validation-results hashes match the imported bytes in this audit. This supports internal consistency and the program's intended order. It does not establish independent external preregistration, prevent a developer from viewing the builder/test file earlier, prove that this was the only run, or create a fresh random sample. The data builder itself contains all five templates. Use “within-run held-out phrasings, selected before final evaluation” rather than “independently preregistered blind study.”

The raw-language probe is inherited from V3 (`source_v3/data/generic_validation.jsonl` and `source_v3/data/sealed/generic_test.jsonl`). These paragraphs have been evaluated in prior iterations, so the final generic probe is a repeated diagnostic, not a newly unseen preservation benchmark. The recorded test includes 32 paragraphs and 4,911 predicted tokens; validation includes 32 and 4,392. Perplexity is token-weighted shifted cross-entropy on at most 256 tokens per paragraph (`run_v5.py:226-235`). Do not call this full WikiText-2 performance.

## 8. Scoring and what the outputs show

Decoding is greedy, one beam, at most 32 new tokens, thinking disabled, with each model's native chat template. The primary score applies Unicode NFKC normalization, case folding, certain answer-prefix removal, whitespace normalization, and limited end punctuation stripping, then requires exact equality to a registered alias (`run_v5.py:204-223`). It is strict normalized short-answer accuracy, not a semantic or reasoning score.

The scorer is intentionally harsher than the older alias-match diagnostic, but formatting compliance and factual recall are coupled. Final factual primary/secondary counts are base 8/9, V3 24/28, V4 32/38, V5 53/53, teacher 42/43 (all /54). The V5 gain is not explained solely by this gap, but some comparator errors are formatting-sensitive. Spanish is directly trained, so the 17/18 Spanish result does not establish transfer to an unseen language.

For controls, the secondary diagnostic is just the primary score, not an independent semantic rescoring. In particular, V5's 0/6 math exact matches must not be translated to “cannot do any arithmetic”: `19 × 6 = 114` and `25 percent of 84 is 21.` are marked incorrect despite containing correct results. The equation response is truncated after “Divide by 3:”. Generic fact errors include semantically correct but unregistered `Hertz (Hz)` and `Volts`. Other errors are substantive, including 128/16 -> 16 and the sequence 4,12,36,108 -> 144. Report the registered score and examples without retrospectively changing it.

V5's sole factual miss is the Spanish Khalji dynasty capital question: it outputs `Bagdad` against accepted Delhi/Siri/Kilokhari variants. Since Baghdad is another written target, this is compatible with associative interference, but one observation does not establish a mechanism.

Relative to V3, V5 gains controls for oxygen (`$O_2$` -> `Oxygen`, largely format-sensitive) and tendon (`bone` -> `Tendon`) and loses the Pacific-ocean control (`Pacific` -> `Atlantic Ocean`). Relative to base, it gains the set-cardinality Python question (4 -> 3) and loses no previously correct control. The observed preservation count is 15/30, while teacher achieves 28/30. Passing the gate is not a guarantee of general ability preservation.

## 9. Attribution, missing comparisons, and publication limits

V5 changes several factors together relative to V3/V4: more supervised prompt exposure, explicit Spanish supervision, answer-continuation/EOS targets, new student-logit residual targets, gradient refinement, and preservation penalties. These are not isolated causal comparisons.

Missing V5-specific controls include unrefined initial bank, zero-delta initialization with identical optimization, randomly selected units, dense/LoRA tuning with matched supervision and compute, supervised hard-label tuning without WSP construction, no-KL/no-drift ablations, teacher-logit distillation, and a shuffled-label refinement control. V3's older shuffled-value result does not substitute for these V5 ablations. Therefore the paper can describe the pipeline's success on this cohort, but cannot identify WSP initialization as necessary or better than simpler tuning.

One seed, eighteen selected facts, three templates/fact, one model pair, and narrow answer types cannot establish robustness to initialization, fact capacity, long answers, new domains, new languages, reasoning, coding, multimodal behavior, or general factual retention. No SWE-bench or SWE-bench Pro task was run in V5. Later experiment results, if discussed, must be clearly separate from this V5 evidence.

No total wall time, optimization time, peak VRAM, GPU utilization, power, energy, or measured inference overhead is available in the imported V5 receipts. Generation seconds differ partly because output lengths differ; they are not a controlled throughput benchmark. An unchanged architecture implies no additional architectural modules, but that is different from measuring zero latency overhead.

## 10. Reproduction and artifact cautions

The source is not a self-contained portable entry point: it expects local `models/student08b` and `models/teacher4b`, a full `source_v3` layout including its selected patch and generic corpora, and a `source_v4` selected patch. `build_v5_data.py` also reads historical follow-up and V4 raw results. The publication should supply these inputs or explicitly map them to existing repository paths and provide setup instructions. Pin immutable model revisions, model-file hashes, source/data hashes, software versions, and all three V5 patch artifacts when possible.

The imported run records PyTorch 2.13.0+cu130 and Transformers 5.5.3. This differs from historical V3's 2.11.0+cu130 and 5.22.1. Record these as observed receipts; do not silently substitute current package versions or assume all versions used the same kernels.

The runner mutates the in-memory student, evaluates, restores the original three matrices, and writes NPZ patches. It does not export and fresh-load a complete V5 model. V3's exact 200/200 full-checkpoint replay cannot be inherited as a V5 result. Strong wording such as “V5 fresh-process deployment replay verified” would require a new check, clearly dated as an audit rather than the original experiment.

The runner verifies the three edited-matrix hashes, not all model parameter hashes at V5 start and end. Because other loaded parameters are frozen and only the explicit writes touch model weights, code inspection supports restricted modification; the receipts do not provide a new whole-checkpoint tensor-by-tensor verification.

Original host paths and a GPU UUID occur in receipts/configuration. Public copies may redact these, preserving numerical results. If any bytes change, provide a new public checksum manifest and retain the original hashes as provenance, explicitly explaining that original hashes do not validate redacted bytes.

## 11. Recommended paper claims

**Supported headline:** “Sparse final-layer refinement improves short-answer recall of 18 selected factual associations in Qwen3.5-0.8B.”

**Supported numerical result:** “On 54 held-out phrasings of the training associations, strict normalized short-answer accuracy increases from 8/54 to 53/54, with 36/36 English and 17/18 Spanish matches. A repeated 32-paragraph language probe shows a 1.47% relative perplexity increase; the small control set changes from 14/30 to 15/30 against base. These findings are conditional on one selected cohort and seed.”

**Necessary attribution:** “The teacher determines historical cohort eligibility and serves as a reference model; V5 optimization uses audited answer strings and student states. The result does not demonstrate direct teacher-representation transfer.”

**Necessary limitation:** “WSP-inspired initialization is combined with supervised optimization and lacks matched initialization/baseline ablations in V5. General capability preservation and broad teacher-to-student transfer remain untested.”

