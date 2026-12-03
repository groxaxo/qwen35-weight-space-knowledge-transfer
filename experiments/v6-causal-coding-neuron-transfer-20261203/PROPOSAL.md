# V6 — Causal Coding Neuron Transfer (CCNT)
Date: 2026-12-03. Status: PROPOSED, NOT IMPLEMENTED OR BENCHMARKED. No model writes, jobs or publication authorized by this design-only stage.

## Objective and baseline
Transfer test-verified software-engineering capabilities from the frozen Qwen3.5-4B teacher into Qwen3.5-0.8B while maintaining its existing capabilities, parameter count and standalone execution. Use the successful V5 methodology as the engineering standard (BF16-aware sparse weight writes, compensation of removed native computation, answer-token optimization, frozen validation/holdout, preservation gates). Main starting student is the original 0.8B with the verified V5 step350 sparse patch applied. Protect the existing 54 V5 units. Also retain an untouched original 0.8B baseline. No claim that 53/54 factual recall transfers coding skill.

Read RESULTS_1000.md and the two existing FINAL_REPORT.json files for measured results. V5 fact writing improved 8/54 to 53/54, PPL +1.47%; the 1000-fact attempt reduced 455/2000 to 305/2000 with PPL 56760.2. The latter initial down-column magnitudes were already unstable before optimization. Not a clean capacity comparison.

## Architecture verified from local configs
| | Teacher | Student |
|---|---:|---:|
| Decoder blocks | 32 | 24 |
| Residual hidden width | 2560 | 1024 |
| Gated MLP intermediate width | 9216 | 3584 |
| Vocabulary size | 248320 | 248320 |
| Attention heads / KV heads | 16 / 4 | 8 / 2 |

Both use gated SiLU MLPs and interleave linear-attention blocks with full-attention blocks. Equal vocabulary sizes alone do not establish matching token IDs; verify tokenizer mappings, rendering and position semantics. The MLP's scalar activation m_j(x) = SiLU(g_j^T x) * (u_j^T x), and its residual contribution is w_j*m_j(x), with x the actual normalized MLP input. A neuron is a gate/up/down triplet, not a hidden-state channel. Direct index-wise copying is invalid because widths differ and learned bases can differ. Cross-model alignment previously failed the functional gate (V3). We must establish it anew for coding.

## Stage 0 — task construction and base rates
- Pin model revisions, weight hashes, software, datasets, seed and hardware. Apply the V5 patch with verified hash only to an isolated in-memory or exported experimental model. Keep original files immutable.
- Develop 200 pilot programming problems; scale to 1000 distinct TRAINING tasks with independent development (>=200) and sealed test (>=200) tasks. Stratify by program semantics, algorithm implementation, bug fixing, refactoring, data transformations, error handling, debugging, test generation and patch construction, languages Python/Go/JS/TS as available. For each task keep expected behavior, executable tests, difficulty, repository/commit/provenance and licensing.
- Split by repository and underlying task/problem family BEFORE any generation, including near-duplicate source/solution detection. Keep all official SWE-bench Pro V2 tasks and their fixing commits, solutions and tests out of training, attribution and selection. Local coding corpus is only a candidate source; inspect its seed/accepted records and provenance before use. No benchmark contamination claim without audit.
- Start with equal evaluation scaffold, prompt, context budget, tool budget, seed, decoding, time and output limits for both models. Use deterministic pass@1: one generated implementation/patch per task, actual tests. Record syntax/runtime failures separately. Teacher reliability is a prerequisite: training tasks where teacher passes tests and V5 student fails form the main gap cohort. Keep shared-success coding tasks for alignment, separate teacher-failure and student-success controls. Do not select the final test on teacher performance; report retrospective gap recovery after unsealing.
- Controls: length/token-type/format-matched code copying or formatting, noncoding logical reasoning, ordinary text, factual QA and unrelated coding tasks. Avoid confusing syntax tokens, Markdown fences or output length with solving code.

## Stage 1 — causal localization in teacher
1. In frozen teacher runs hook gate/up projections, post-SiLU product and down contribution. Record streaming token-stratified means, variances, energy and gradient x activation / attribution-patching scores; positions: instruction, code inspection, plan, semantic edit, code generation, error/test feedback, EOS. Use microbatches, selected positions and FP32 summaries; do not retain every full activation.
2. Rank candidate units by coding selectivity against matched controls and effect on verified solution-token loss/margins relative to baseline. Rank separately by task family, role, and layer. Gradient-based attribution is screening, not proof. Verify top-ranked groups with exact ablation, replacing with matched-control mean/resampled activation; use zero-ablation as sensitivity check. Compare random and matched high-activation but nonselective groups of equal size. Test effect on executable task success (not just likelihood) on independent development tasks. Perform rescue by restoring the original activation. Report null/negative results and collateral changes. Measure collective effects, not sum of individual neuron scores.
3. If selectively ablating candidate MLP groups does not degrade coding performance more than matched controls, do not label them coding neurons. Check attention/recurrent components as a diagnostic; MLP-only transfer may not capture algorithmic state or multi-step computation. Do not silently widen scope.

## Stage 2 — two coordinate maps and direct projected transplant
Capture teacher and student normalized MLP input x_T, x_S and MLP residual outputs on the same prefixes (teacher-forced on identical verified token sequences, and teacher evaluated offline on student-generated prefixes). Use only prefix-available information. No donor future solution token or gold test label injected during evaluation. Check token alignment, including special tokens. Candidate layer pairs use relative depth and attention-block role as initial hypotheses, selected by intervention performance, not geometric similarity alone.

For column vectors, learn A: student input -> teacher input (2560 x 1024) and B: teacher output contribution -> student residual (1024 x 2560). Use separate calibration of input and output domains. Fit regularized least squares and PCA + Procrustes rotation/scale alternatives on paired training anchors only, including coding and noncoding prefixes. Validate held-out mapping error, norm statistics and functional interventions on validation tasks. Centered Procrustes maps contain offsets; for native biasless MLP weights use a no-bias regression to emulate the actual gate/up preactivations; if offset cannot be approximated, reject that candidate rather than silently introducing biases.

For teacher unit j with columns g_T,u_T,w_T, direct projected weight initialization is:
  g_hat = A^T g_T
  u_hat = A^T u_T
  w_hat = B w_T
This is exact only if the input and output relationships hold on the relevant distribution; dimensionality reduction necessarily discards some information. For a set of neurons, target mapped residual D = B sum_j w_T,j * m_T,j. B must be fitted/validated for MLP contribution outputs, not assumed to be a hidden-state map. Compare full projection vs reduced-rank maps (rank 128/256/512 within width), fit on calibration anchors, test on unseen task families.
- In student, inject a bounded mapped contribution at selected MLP output positions; keep unrelated residual components unchanged. Compare actual generated solution success and next-token loss against no intervention, wrong-task donor, shuffled neuron identity, random matched-norm direction, and native student oracle. Evaluate on prefix-only aligned traces, with identical output-token and tool budgets. Normalize dose relative to student residual norm and validate scale. Test direct input-derived projected neuron responses as well as offline teacher contribution injections; the latter may demonstrate a useful target but not that student can compute it unaided.
- Only causally beneficial, robust maps enter permanent-write stage. If all fail, stop direct-transplant claim; native V5 coding writer / output distillation remains separate comparator.

## Stage 3 — V5-based permanent sparse writer
Two proposed arms: (A) projected neuron triplets initialized from the teacher and optimized in student coordinates; (B) student-native keyed units fitted to causal mapped teacher residual targets. Use original student MLP outputs plus compensation, not add teacher residual on top of a lost native contribution. For actual student input x:
  Delta(x) = W_new[:,J] m_new,J(x) - W_old[:,J] m_old,J(x)
  desired new contribution = mapped teacher target + removed original contribution
On preservation anchors the desired Delta is zero. Use near-silent or low-importance student units selected by multi-domain activation * value norm and causal impact. Do not touch the previous V5 factual units. Consider interpolating transplanted triplets from original values; fit output columns jointly for selected groups with constrained ridge/QR/SVD. Solve FP64 on CPU or stable FP32/FP64 on GPU with normalized feature columns and explicit ridge floor, record singular values/condition estimates, reject degenerate keys. Quantize to BF16 and retest actual network. Numerical constraints are part of the solve, not post-hoc clipping that invalidates compensation. Record actual per-column norm ratios, residual-delta percentiles and anchor KL. Predeclare norm cap sweep of 2/4/8 times comparable native column norms with stable layer-median floor for near-zero reference norms. Reject excessive drift; no unconstrained 85.5-scale weights. Relative residual norm/anchor KL and actual BF16 generation both required. Use trust-region steps, gradient clipping and rollback.

Multi-layer update requires actual network forwards, because earlier edits change later activations. V5's cached single-last-layer surrogate cannot simply be reused on stale hidden states; recapture after each accepted block, then run end-to-end multi-layer sparse optimization in BF16 with FP32 masters, gradient checkpointing and frozen untouched tensors. Teacher offline, cached teacher targets only. CE applies to the complete solution sequence including termination, not merely first token; optional teacher soft-logit KL on verified solution prefixes (if tokenizer IDs match, top-k + tail mass) and aligned residual loss. Preserve original V5 logits on independent anchors.
  L = CE_verified_code + lambda_T * KL(teacher || student)_code
      + lambda_R * mapped_residual_error
      + lambda_P * KL(V5 || edited)_preserve
      + lambda_D * relative_residual_drift + norm_constraint
Use equal token/update budgets and identical evaluation for all comparator arms. Start with V5 preservation coefficients 4,12 as reference only (normalize losses by tokens/layers), tune on development, not final. No claim of a gradient-free method if gradients refine weights.

## Stage 4 — capacity schedule (proposal, no measured result)
Use incremental nested budgets; a budget is TOTAL modified coding units, not one per task. Protect V5 units and cap new units per layer to ~5% (<=179/3584) unless independently justified.
| Total coding units | Minimum participating layers suggested | Mean units/layer | Share per layer | Maximum edited entries (3*1024*units) |
|---:|---:|---:|---:|---:|
|128|4|32|0.89%|393216|
|256|4|64|1.79%|786432|
|512|8|64|1.79%|1572864|
|1024|8|128|3.57%|3145728|
|2048 optional|12|~171|4.77%|6291456|
Actual layers selected by causal validation, no fixed requirement to fill unqualified layers. Maximum final neuron count and parameter count unchanged. No forced 2048 run if earlier stage fails. Increment by 32–128 units, test on dev after each patch and combined groups, rollback when preservation fails. Compare 54-unit V5-style budget control to distinguish benefit of methodology from parameter budget.

## Stage 5 — controls and evaluation
Arms: untouched 0.8B; V5 factual patch/no coding update; 4B frozen teacher; direct projected transplantation (no gradient), direct projected + V5 refinement; teacher residual V5 writer; native V5 writer using identical verified teacher solutions but no teacher activations; shuffled teacher-neuron/projection and matched-random selected-neuron controls; matched-budget standard teacher-output SFT/KD or LoRA (merge when appropriate), matching token count and comparable trainable parameters. All use same task splits; only training/development selects candidates. If causal initialization does not outperform native/output-only arms at matched budget, do not claim neuron transfer adds benefit.

Primary metrics: executable task pass@1 (unit tests, regression tests, patch applies, reproducible isolated environment); absolute teacher-gap recovery = (edited - V5)/(teacher - V5) only if positive denominator; count teacher-success/V5-failure recoveries and losses on previously passing tasks; paired bootstrap CIs by task/repository and paired exact tests, report counts by difficulty/language; no cherry-picking. If teacher has no measurable advantage on task family, no meaningful teacher gap to transfer; report separately.

Proposed gates, fixed before sealed evaluation:
- Development: >V5 code pass@1, practical target >=5 percentage points, improved on multiple task families; preserve generic PPL <=1.05*V5 and <=1.05*original 0.8B; unrelated factual/math/instruction-following controls <=2pp absolute loss vs V5 (and report paired losses); V5's prior fact suite at least 51/54 as a known regression test, plus fresh held-out fact/control prompts. Original 54 prompts are already exposed, not a new independent test.
- Test: independent executable code suite same gates with paired uncertainty; claim gain only if interval excludes zero. A 200-task pilot may be underpowered; inconclusive is not success. For SWE-bench Pro V2, first pre-register representative fixed 50-100 task diagnostic slice by repo/language; evaluate frozen winning student and teacher using identical locked scaffold. Full official public split 642 tasks (11 repos, 2026-09-22), if resources permit. No test tasks used for training, neuron selection or tuning. V2 uses fail-to-pass plus pass-to-pass and regrades patches on pristine image; use official locked network protocol. Report resolve rate and task counts, distinguish subset from official full benchmark, no prediction of score. If both teacher/student are near floor, use micro/meso coding tests to identify skills, not claim SWE Pro transfer.
- All final arms run without teacher, intervention hooks, answer context or retrieval oracle (normal benchmark tools allowed equally for repository tasks); save compact patch plus standalone checkpoint if eligible. Fresh process reload, verify tensor hashes and repeated predictions, verify all untouched tensors unchanged. Publish only when requested.

## One-3090 execution and storage
Use 12700 GPU scheduler with count=1, sequential teacher and student. BF16 4B weights ~8–9 GB, 0.8B ~1.5 GB; actual memory with activations/backprop must be profiled. Streaming statistics, microbatch 1–4 for teacher attribution, short 512–2048 token windows first; top-k logits/selected feature captures to CPU disk, avoid full vocab logits over every token. Limit caches and use activation checkpointing for earlier layer training. Preserve production services. Current host disk free ~42 GB, inadequate assurance for full SWE Pro image cache; inspect image sizes, use small batches with explicit storage budget and only owner-authorized cleanup. Run untrusted generated code in network-isolated, nonprivileged ephemeral containers with no host secrets or writable host mounts; regrade clean patch. No new jobs launched in proposal stage.

## Research basis
- Stanford Hazy Research, Plato's Key, 2026-11-25: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key . Functional factual state swapping via rotation/scale, not permanent cross-size neuron transplantation or coding-skill transfer.
- Skianis & Likas, Weight-Space Programming: https://arxiv.org/abs/2611.26841 ; https://github.com/y3nk0/weight-space-programming-study . ICL residual writing into MLPs; prompt sensitivity, not proof of cross-model skill copying.
- Zhang & Nanda, activation-patching best practices: https://arxiv.org/abs/2309.16042 .
- Kramar et al., AtP*: https://arxiv.org/abs/2403.00745 . Efficient approximate attribution followed by actual interventions, with false-negative limitations.
- SWE-bench Pro V2 official dataset: https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro ; https://github.com/scaleapi/SWE-bench_Pro-os ; https://labs.scale.com/leaderboard/swe_bench_pro_public_v2 .

## Required outputs
Teacher baseline + task-level pass logs, attribution heatmaps, causal ablation/rescue receipts, map-fit statistics and intervention controls, per-layer neuron inventory, patch hashes, capacity curves, weight and preservation audits, code test receipts, sealed benchmark result, standalone replay receipt and honest go/no-go report. All metrics in this proposal are planned targets except explicitly cited previous measured V5/1000 results. No new coding transfer has been measured.
