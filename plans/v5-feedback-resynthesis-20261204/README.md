# V5 feedback resynthesis: implementation and research plan

**Status:** proposed implementation; no new inference, training, weight edit, or GPU experiment has been run for this plan.

**Date:** 4 December 2026, Pacific/Auckland.

**Decision:** make frozen V5, a fresh complete implementation, and current executable feedback the main path. Establish that workflow before attempting to compile its behavior into weights.

This plan answers three separate questions: whether fresh rewriting helps, whether execution feedback helps, and whether V5 contributes beyond the original 0.8B checkpoint. The existing result does not separate them. Permanent behavior editing and cross-model transfer are later questions with separate gates.

## 1. Evidence and the decision it supports

The completed [V11-r2 report](https://github.com/groxaxo/qwen35-weight-space-knowledge-transfer/blob/9e98ae08b4eb0cb6eeadc3950201d536210738b5/experiments/v11-r2-feedback-repair-20261204/RESULTS.md) evaluated 17 previously exposed failed candidates. Each success required all three visible and seven withheld assertions.

| Frozen arm | Visible passes | All-ten passes |
|---|---:|---:|
| V5, repair with execution feedback | 2/17 | 1/17 |
| V5, fresh implementation with execution feedback | 6/17 | 4/17 |
| Original 0.8B, repair with feedback | 1/17 | 1/17 |
| Teacher 4B, repair with feedback | 16/17 | 16/17 |
| Mapped teacher activation | 2/17 | 1/17 |
| Native, random, and shuffled activation controls, each | 2/17 | 1/17 |

Fresh implementation gained three cases and lost none relative to V5 repair with feedback. The recorded paired-bootstrap interval for that difference includes zero. These are exploratory development results, not an independent coding benchmark or evidence that feedback alone caused the gain. Fresh implementation without feedback was not measured.

The four fresh-arm successes were sum_of_odds, fetch_user_data, convert_to_tuple, and find_longest_palindromic_substring. The fresh arm still failed 13 cases. Eleven fail visible checks; generate_random_word and format_time pass all visible checks but fail withheld checks. Adding retries triggered only by the existing visible failures would leave those two unaddressed.

The teacher passes 12 of these 13 remaining cases, but its quicksort implementation omits the pivot. Teacher-generated code must therefore be verified before it supplies calibration targets. Its 16/17 score is a reference result, not a guaranteed ceiling or a source of ground truth.

The mapped intervention added no executable repairs over its controls. Its held-out alignment relative error was approximately 0.989, and the held-out loss improvement was not established against random control. A better geometric score or a larger edited-unit count is not a substitute for working code.

See [FAILURE_AUDIT.md](FAILURE_AUDIT.md) for all 13 diagnoses and [evidence_snapshot.json](evidence_snapshot.json) for extracted receipts and source hashes. The frozen historical results remain unchanged.

## 2. Remaining differences that the next implementation must resolve

| Current implementation | Required change | Why this matters |
|---|---|---|
| One fresh attempt receives feedback about an earlier candidate | Execute each current attempt and rebuild feedback from its own receipt | A fresh answer can introduce a completely different defect |
| Bare assertion text and exception string | Structured input, expected value, actual value and type, violated property, and resource outcome | Missing imports, tuple shape, percentage scaling and boundary errors become observable |
| Three visible assertions are the stopping oracle | A public suite containing declared examples and predeclared contract properties | Visible success alone missed randomness and day wraparound |
| No fresh-without-feedback arm | Fixed factorial with candidate present/absent and feedback present/absent | Separates rewriting from execution evidence |
| One attempt versus proposed retries | Matched call and generation caps, with a diverse restart comparator | Extra attempts must not be mistaken for a feedback effect |
| Repair cohort comes from old V5 failures | Shared external failure cohort for diagnosis; all-task cohort for checkpoint utility | Avoids selecting a model comparison on one model's failures |
| Activation/loss improvements are optimization signals | Executable causal improvement and free generation are advancement gates | Teacher-forced prefixes and similarity can hide inference failure |
| More neurons were an intended route to precision | Increase capacity only after a causal target works and its sparse approximation is inadequate | Prevents scaling an intervention that has no demonstrated benefit |

A fixed weight edit cannot contain future task-specific execution outcomes. The possible compilation target is a procedure for using feedback, or a specific output failure. Current execution evidence must remain an input.

## 3. Fidelity to the foundational sources

### What the sources establish

**[F1] Plato's Key** is an official research blog about transferring factual-retrieval states. It uses centered rotation plus scale, subjects separated across fitting and evaluation, and behavioral swap controls. It does not establish coding-skill transfer or one-to-one neuron correspondence. Keep this as an optional branch.

**[F2] The WSP study** measures a useful same-model contextual shift and installs gated MLP updates under a gradient-free experimental protocol. Its scope does not establish coding repair. Format sensitivity, interference between edits, and preservation are relevant constraints.

**[F3] Sparks** diagnoses a Qwen thinking-loop direction and removes it from selected MLP outputs; a nonlooping model did not show established math improvement. The broader WSP concept permits gradients, although those reported experiments prohibited them. Treat loop removal as a hypothesis requiring matching local evidence.

**[F4] The official WSP code** releases seven stored edits and their rechecking notebook, rather than the full editor harness. Reuse the documented logic; do not claim an exact reproduction from unavailable components.

### The actual V5 implementation

The pinned [V5 source](https://github.com/groxaxo/qwen35-weight-space-knowledge-transfer/blob/30461cad7c307994eec5d11efaadd7397e8f6d60/experiments/v5/evidence/run_v5.py) differs from a contextual-shift compiler.

Its initial logit_targets() requests a local, first-order final-RMSNorm Jacobian displacement toward a correct-token logit margin of +3 over the strongest rival. It caps the displacement norm at 0.45 times the original residual norm, then calls the keyed-memory compiler. Clipping and compilation do not guarantee that the requested or actual margin is achieved. It subsequently optimizes the selected MLP entries with:

$$
L = CE_{answer} + 4 KL(p_{base} || p_{edited}) + 12\,relative\_anchor\_residual\_MSE.
$$

The selected checkpoint uses 350 refinement steps, BF16 casts with straight-through gradients, and cached last-block states. There are 54 edited triplets for three trained forms of each of 18 selected associations. This is a sparse WSP-inspired compiler plus supervised refinement. It is not evidence of successful teacher-state transfer.

Consequently, the immediate workflow keeps V5 frozen. A later experiment must compare contextual compilation, V5-style margin initialization plus refinement, and a matched refinement-only initialization. Otherwise, any gain cannot be attributed to the compiler.

The existing [V5 report](https://github.com/groxaxo/qwen35-weight-space-knowledge-transfer/blob/30461cad7c307994eec5d11efaadd7397e8f6d60/RESULTS_V5.md) establishes a bounded factual result: 53/54 short-answer phrasings across 18 selected associations. That does not imply a coding gain.

## 4. Fresh implementation with feedback: proposed runtime

### 4.1 A versioned task contract

Each admitted task has an immutable ID, original source and license, normalized contract, function signature, allowed imports/effects, input domain, public examples, public properties, and a separate withheld suite.

A curator resolves contradictions before model generation. Corrections receive new task versions; the historical benchmark is never silently rescored under changed requirements. Unsupported side effects, missing lookup data, or unresolved ambiguity exclude a task before outcomes are known.

Public properties come from the supplied specification, never from inspection of withheld failures. Examples include output shape, sorting order and multiset preservation, case invariance, bounded iteration, and explicit wraparound examples. Their precise implementations and seeds are frozen before generation and supplied equally to comparison arms.

Stochastic requirements need a declared distributional or controlled-seed test with a documented false-rejection risk. “Two calls must differ” is not a reliable absolute oracle. If a task does not define its stochastic contract sufficiently, exclude it from the deterministic primary score and report it separately.

### 4.2 A bounded controller

The initial policy permits three candidates total: an initial fresh implementation and at most two subsequent fresh implementations. Each generation has a 512-new-token cap, for a total cap of 1,536 generated tokens per task. These are proposed initial settings, not measured optimum values.

1. Generate a complete implementation from the contract and public suite.
2. Extract code, record extraction decisions, and run parse, signature and policy checks.
3. Execute the candidate in the existing isolated CPU sandbox.
4. Record feedback tied to that exact candidate hash.
5. Retain the best candidate under a fixed public-only selection rule.
6. If all public checks pass, stop. Otherwise, open a new context with the original contract, the current structured feedback, and a bounded history of relevant failures.
7. Generate a complete replacement. Do not paste the previous implementation into this main path.
8. After stopping or exhausting the budget, select once and send only that candidate to withheld evaluation.

The best-candidate key is, in order: all public checks passed; number of public checks passed; absence of a confirmed resource failure; valid parse/policy; earliest attempt. A replacement with worse public behavior does not displace a better retained candidate. No hidden result can affect retries, candidate choice, or checkpoint selection.

The feedback history retains up to three distinct failure categories plus IDs of satisfied constraints. It must not grow into an accidental copy of the original candidate. Tracebacks are normalized to exception class, location and useful data; source lines and prior implementation bodies are excluded.

### 4.3 Structured feedback

The receipt records task/version, candidate SHA-256, suite SHA-256, attempt number, check ID, observed outcome, tested input, expected value or property, actual value and type, exception, and execution limits. Observations and proposed diagnoses occupy separate fields.

For new tasks, typed call cases capture the return value once. Do not execute a random or stateful function again solely to print an “actual” result. Legacy opaque assertions either use a verified adapter or remain explicitly opaque; do not invent expected values from an assertion parser.

Bound display size and serialize only supported values inside the sandbox. A feedback renderer must preserve failures relevant to the current candidate and declare any omitted detail. The initial input cap is 4,096 tokens, with at most 768 for rendered feedback; deterministic omission rules are frozen on development data. Never silently truncate the contract, signature or public suite. Admission checks reserve the feedback budget and chat-template overhead; oversized tasks are excluded under a fixed pre-outcome rule or placed in a separately declared long-context stratum.

Useful categories are parse/incomplete output, signature or output contract, missing dependency, runtime exception, incorrect result, nontermination/time limit, memory limit, and unresolved infrastructure error.

### 4.4 Instrument generation and grading

Record raw text, token IDs or a reproducible token count, input/output token counts, stop reason, elapsed time, GPU identity, decoding settings, seed, model and patch hashes, prompt hash, code hash, parser decisions, and every execution receipt.

The robot output is visibly repetitive and incomplete, but the old record does not establish an exact stop reason. The new runner must distinguish EOS, token cap, explicit stop condition, and generation failure. Repetition detection may improve diagnostics; any early termination policy needs its own predeclared rule and matched control.

Reuse the corrected resource-grading behavior. An inspected OOMKilled container is a failed candidate. An unknown exit 137 is unresolved infrastructure, not automatically a model failure. Regrade the retained raw generation after infrastructure recovery; do not resample a more favorable answer. Unresolved infrastructure blocks a complete confirmatory score. Any partial report retains the fixed denominator, marks incompleteness and provides sensitivity bounds; cases are neither dropped nor silently counted as model failures.

Preserve the pinned Docker image, 512 MiB memory, one CPU, 64 PIDs, 20-second wall limit, no network, read-only root and unprivileged user. Container state is inspected before cleanup, and cleanup occurs on every path.

## 5. Experiments that identify the contribution

### Experiment A: deterministic factorial on development

Use the same externally supplied faulty candidate for all four cells on each task. Eligibility depends only on the declared public failure, never on withheld results.

| Mode | Without execution receipts | With execution receipts |
|---|---|---|
| Candidate present: anchored repair | A1 | A2 |
| Candidate absent: fresh implementation | A3 | A4 |

Run this factorial for both original 0.8B and frozen V5. All cells receive the same specification, signature, public assertions, output instructions, permitted imports and one 512-token greedy attempt. Only the declared candidate and receipt factors change. Actual expected values already present in public cases remain available in every arm.

A4 minus A3 isolates the receipt contribution within fresh generation. A4 minus A2 estimates the effect of omitting faulty source when feedback is present. A1/A2/A3/A4 do not establish checkpoint superiority on all tasks; that question belongs to Experiment B.

Call these matched call and generation caps, not equal compute. Input lengths differ, so measure prefill/input tokens, actual output tokens, latency and GPU time. Run order should be blocked or interleaved to reduce machine-load confounding.

### Experiment B: bounded workflow on all tasks

Compare four policies on the same complete task set:

- V5 fresh generation with current execution feedback.
- V5 independent fresh restarts without execution receipts.
- Original 0.8B with the same feedback policy.
- Original 0.8B with the same restart policy.

Every policy has the same three-candidate cap, 512 tokens per candidate, public selection rule and test-call cap. No-feedback policies still execute candidates for public selection but never place outcomes in the next generation prompt.

Identical greedy restarts would repeat the same answer. Therefore this experiment uses a shared seeded sampling schedule, separately from deterministic Experiment A. The draft starts at temperature 0.6, top-p 0.95, top-k 20, thinking disabled, and seeds 20261204/20261205/20261206 for candidate positions. These are design choices to check and freeze on development data, not a claim of optimal sampling.

Derive each task's seeds deterministically from its immutable ID and the candidate-position seed; keep that derivation common across arms and record batch/generation settings. Isolate or reset RNG state per task and attempt so batching, run order and another task's early stop cannot change its draws. For the initial implementation, one trajectory per task/arm is the primary analysis. A seed-robustness sensitivity study can be frozen in advance; repeated trajectories remain clustered by task and are never counted as independent tasks.

Primary contrast: V5 feedback policy minus V5 restart policy, on final selected programs across all tasks. Checkpoint and anchored-repair comparisons are secondary. The 4B teacher can be evaluated as a separate reference after protocol freeze; its test solutions cannot enter student prompts or training.

### Data and statistical plan

The exposed 17 tasks are engineering fixtures only. Keep the original sealed 32 tasks reserved as a small independent supplement; their contents are unnecessary for implementation or tuning.

The initial data target is 1,000 newly admitted task families: 200 calibration, 200 development, 600 untouched confirmation. This is a proposed collection target, not an existing dataset or a promise of sufficient power. Split by task template and near-duplicate implementation family, using text, AST/reference and semantic review where available. Record source revisions/licenses and overlap with prior experiment pools. “New to this experiment” does not mean absent from model pretraining.

Estimate paired discordance on development data. Before opening final results, choose the final sample size needed for the prespecified minimum useful effect; collect additional confirmation families if 600 is inadequate. Do not change sample size after looking at final scores.

Primary outcome is complete public-plus-withheld functional success of the selected candidate. Also report first-attempt success, success by candidate position, wins/losses/ties, invalid-code rate, resource failures, public-pass/withheld-fail rate, latency, tokens, test calls and correct tasks per GPU-hour.

Use task-family-clustered paired intervals; do not treat assertions or variants as independent observations. Specify one confirmatory contrast. A paired exact test is suitable for a single independent task per family; otherwise use a family-level permutation or bootstrap procedure. Secondary significance claims require multiplicity handling and should not replace the primary result.

Proposed engineering target: at least five percentage points of improvement and a paired 95% lower bound above zero for the primary contrast, without a predeclared unacceptable cost increase. Five points is a chosen usefulness threshold, not a result or a requirement from a paper. Record the actual accuracy-cost frontier and set any hard cost ceiling before confirmation. If the interval crosses zero, label the result inconclusive.

## 6. Later weight-space work: compile only a demonstrated behavior

This stage starts only after the feedback policy shows a development benefit under matched budgets. If the workflow confirmation set has already been opened, register a new independent confirmation set for weight editing; the earlier set can provide only diagnostic evidence. The weight-edit confirmation set stays inaccessible throughout fitting, localization and architecture selection.

### 6.1 Establish a native contextual target

Construct verified calibration trajectories showing how to interpret execution feedback and produce complete code. Teacher proposals are accepted only after independent execution against the calibration task's full contract. Teacher-written tests alone do not certify teacher-written solutions.

First test whether frozen V5 improves with these demonstrations or a concise procedure in context. Both supported and unsupported conditions still receive the current task's real feedback. The measured target is the benefit of the procedure/demonstrations, not the task-specific receipt itself.

Measure student-native residual differences at precisely recorded layers and token positions. Begin with the prompt/answer boundary. Teacher-forced traces may help fit a target but cannot serve as the success gate: intervention evaluation must generate from the real inference prefix without correct-code prefixes.

Test no intervention, native intervention, norm-matched random direction, shuffled task/receipt pairing, and shuffled demonstrations. A group average of active units is not a discovered coding circuit. Require executable development improvement, useful effect size, exact hook-removal replay and preservation before writing weights.

If a single boundary injection cannot influence long code usefully, localize the failure before introducing broader interventions. Position- or phase-conditioned targets are a new extension requiring new controls, not a consequence already established by the sources.

### 6.2 Write a narrowly gated sparse update

The proposed compiler uses actual normalized MLP inputs and gate/up/down features, in the live architecture. It preserves the displaced selected-unit contribution through the repository's compensated solve:

$$
A_{new} C_{new} \approx D + A_{old} C_{old}.
$$

This compensation is a repository engineering adaptation; it is not presented as an equation reproduced from the official scripted baseline. Negative anchors use desired change D = 0. Weight anchor families separately so thousands of raw-text tokens cannot dilute code or factual preservation.

Fit gates against competing contexts with the same formatting: valid code, ordinary coding questions, feedback-present tasks, and unrelated instructions. A generic coding-format detector is too broad to assume safe behavior. Record activation selectivity and actual behavioral interference.

Protect the existing V5 edit and record any coordinate overlap. Disjoint coordinates still can interfere. Quantize the proposed gate and up weight rows to BF16, recompute activation features through the actual numerical path, then solve the value columns. Validate the quantized, saved-and-reloaded full model under free generation.

Start with a deliberately small capacity ladder, for example 4, 16 and 64 additional triplets, selected on development only. These counts are hypotheses, not established sufficiency. Increase capacity only if the native intervention works, the current sparse fit has measurable target approximation error, and preservation still holds. Do not sweep counts after seeing confirmation results.

### 6.3 Separate writing from refinement

Compare no new patch, closed-form contextual compiler, that compiler plus V5-style refinement, V5-style margin initialization plus refinement, and refinement from the original selected coordinates. Use the same training examples, trainable coordinates, optimization budget, stopping rule and preservation anchors for comparisons that attribute initialization.

A shuffled-context or matched-norm random initialization controls content-specific benefit. Label gradient-free and refined arms explicitly. Preserve all attempted patches and failed gates; do not publish only the best-looking edit.

Evaluate the patch both on top of V5 and on the original checkpoint where meaningful, to quantify interaction with the factual edit. Current feedback remains identical for edited and unedited models.

### 6.4 Preservation and promotion

Keep original V5 factual outputs, alternate phrasings, already-working code, output-format behavior and a broader ordinary-text probe in the preservation suite. Separate development anchors from final preservation tasks.

Suggested development gates are no lost original V5 regression fixture, no lost previously correct code fixture, and relative perplexity increase at most 5% on the declared probe. These conservative engineering gates do not establish broad preservation.

For final assessment, freeze a code noninferiority margin, initially two percentage points, and collect enough independent tasks to resolve it. The proposed rule requires the lower bound of the paired 95% interval for edited-minus-V5 code success to exceed -2 percentage points. Report per-case regressions even if an aggregate gate passes. A checkpoint is promoted only after full reload, exact rollback replay, executable confirmation and the predeclared preservation gates.

## 7. Optional cross-model transfer

Plato-style mapping remains a separate experiment that cannot block the useful feedback workflow. Require a working native student intervention and a teacher intervention that improves executable behavior before fitting a donor-to-recipient map.

For the paper-faithful reference, fit a centered rotation on independent aligned tasks, derive its global scale from the recipient/donor calibration spread, and select layers by development transfer behavior. Keep random, shuffled and native controls. Any additional dose or scale sweep is an explicitly labeled extension. For differences, apply only the linear part of an affine map; means cancel. Do not copy teacher rows into incompatible student coordinates or call a group activation an identified neuron correspondence.

The new task domain is an explicit extension beyond factual-key transfer. Promotion requires task improvement beyond the native and shuffled controls, then successful sparse writing and preservation. Geometry alone is insufficient.

The Sparks loop hypothesis is also optional. Distinguish repetitive model output from an infinite loop in generated Python: the latter is a program-logic error, not evidence of the former neural direction. The official Qwen card warns about thinking loops [F5], while the current experiments disable thinking. Reproducing the published layer indices without a local causal diagnosis is unjustified.

## 8. Implementation packages and acceptance criteria

| Package | Proposed modules | Acceptance evidence |
|---|---|---|
| P0: contracts and receipts | task_contract.py, public_suite.py, receipt_schema.py | Versioned coherent fixtures; expected/actual captured once; hidden data absent from prompts |
| P1: controller | feedback_render.py, resynthesis.py, candidate_select.py | Every feedback record matches its candidate hash; bounded retries; best candidate retained; both visible-only failures caught by declared properties |
| P2: experiment runner | factorial.py, workflow_eval.py, report.py | All arms have identical IDs/caps; seeded restart diversity; complete denominators; accuracy and cost reported |
| P3: native causal target | context_capture.py, causal_eval.py | Executable gain over no-op/random/shuffled controls from a real generation prefix |
| P4: sparse compiler | compile_feedback.py, preservation.py | Quantized fit, full reload, displaced contribution accounting, baseline/refinement controls and preservation |
| P5: optional donor map | teacher_map.py | Additional executable benefit beyond native controls; independent calibration and confirmation |

These are planned modules, not files claimed to exist. Reuse the corrected V11-r2 sandbox and parsers through a pinned copy or explicit dependency; do not mutate the historical experiment package. Add tests only for substantive controller risks: cross-candidate receipt attachment, hidden leakage, resource classification, stochastic double execution, budget accounting, and deterministic public-only selection.

On host 12700, reuse the ai-toolkit environment and existing official checkpoints. Run on one free RTX 3090 selected by UUID immediately before work starts; load teacher and student sequentially, record device ownership and model hashes, and avoid preempting another job. Estimate duration from a small development throughput measurement rather than inventing a runtime.

Archive each completed stage in its own experiment folder and publish a branch with protocol, source hashes, raw generations, execution receipts, paired results, costs and gate decisions. Keep large model checkpoints outside Git and publish reconstructible sparse patches only when a patch is actually produced.

## 9. Decision sequence

1. Implement contract normalization, richer receipts and the bounded fresh-context controller.
2. Use the 17 exposed cases to debug those mechanisms, without treating a higher fixture score as new scientific evidence.
3. Run the deterministic factorial and matched-budget iterative policies on fresh development tasks.
4. Freeze one primary policy, comparator, decoding schedule, sample size, cost rule and statistical procedure.
5. Confirm the workflow once on untouched tasks.
6. If the workflow works, establish a native contextual causal target and test sparse compilation separately.
7. Revisit teacher transfer only if it can improve the working native path.

The next defensible claim is that V5 uses executable feedback to produce better complete implementations under a controlled budget. A later claim that a sparse edit improves that behavior needs its own causal and preservation evidence.

## References

- **F1.** Cheng, Liu, Yau and Ré. [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), official Hazy Research blog, 25 November 2026. No associated official paper/code release was located during this review.
- **F2.** Skianis and Likas. [Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/html/2611.26841v2), arXiv:2611.26841v2, 23 November 2026.
- **F3.** Takehi, Teoh, Zhang and Khattab. [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), official author blog, 2 November 2026, clarification added 12 November; [released logs](https://github.com/RikiyaT/lm_understand-logs).
- **F4.** Skianis and Likas. [Official WSP study code and rechecking notebook](https://github.com/y3nk0/weight-space-programming-study).
- **F5.** Qwen. [Official Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/README.md).
- **F6.** Zhang and Nanda. [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042), ICLR 2024. This supports explicit intervention/metric controls; the coding protocol here is our proposed extension.
- **F7.** Meng, Bau, Andonian and Belinkov. [Locating and Editing Factual Associations in GPT](https://rome.baulab.info/), NeurIPS 2022. Factual association editing is related background, not validation of coding repair.

All proposed thresholds, task counts, controller modules and staged decisions above are this project's design choices. They are not reported outcomes from the cited sources.
