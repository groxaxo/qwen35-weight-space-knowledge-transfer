# Revised Qwen3.5 factual transfer procedure

This experiment transfers selected factual associations from the official Qwen3.5-4B teacher to the official Qwen3.5-0.8B student on the `.54` machine. It tests a gradient-free procedure for writing verified activation changes into existing student MLP parameters. It does not measure transfer of all the teacher's knowledge, reasoning ability, vision capability, or general intelligence.

The executable specification is `experiment.json`, with the additional generic-text preservation rule in `preservation_protocol.json`. Actual outcomes belong in `RESULTS.md`; successful execution of the code is not itself evidence of useful knowledge transfer.

## Source methods and what is adapted

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) describes an affine rotation and scale between model representations, followed by replacement at the last subject token. Its calibration uses facts recalled by both models, and functional transfer determines useful sites. Our implementation fits this full-state map separately from the WSP intervention.

[Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/html/2611.26841v2), particularly Section 5 and Appendix A.7, describes measuring an ICL residual shift at the final prompt token and writing it through keyed MLP units. The [official repository](https://github.com/y3nk0/weight-space-programming-study) provides the accompanying implementation. Our extension writes separate fact-associated values, compensates for the removed original units, and verifies actual BF16 weights. This is an independent adaptation, not a reproduction of the paper's tasks or forward-pass budget.

The original [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) motivates direct inspection and modification of weights. It does not establish a universal way to compress all factual knowledge into a much smaller model.

## 1. Establish a real recall gap

The new factual dataset contains 1,024 calibration candidates, 192 editing candidates, 64 locality anchors, and 64 separate locality subjects. Subjects are disjoint across these pools. Editing candidates use birthplace, deathplace, capital, and formation-place relations, avoiding the manufacturer/parent-company problem in the previous experiment. The original CounterFact `target_true` field supplies the initial labels; counterfactual replacement labels are not written as facts.

The teacher must answer both eligibility phrasings correctly. The student must miss both. The student must then answer all four writing phrasings correctly when supplied with the verified fact. At most 24 candidates are selected in stable ID order. Only training prompts are consulted during this process.

The primary scorer accepts bounded aliases inside an explanatory sentence, rather than requiring the response to begin with the label. It conservatively flags uncertainty, negation and known contradictory labels. This is a transparent string-based evaluator, not a semantic truth oracle.

An independent source audit reviews the selected teacher answers, student misses and factual labels. A valid historical or geographic alternative cannot be treated as missing knowledge. Unresolved facts are excluded before fitting. Additional source-supported aliases are registered before validation and remain outside the model's inference payload. Raw captures and original dataset files are retained unchanged.

The final test has three withheld phrasings for each retained edited fact. These are three tests of one association, not three independent new facts. Locality subjects are separate. Same-subject controls are development controls and are explicitly distinguished from independent final evaluation; several test spelling rather than an additional factual relationship.

## 2. Capture the correct internal quantities

The runtime loads one text-only BF16 model at a time. It uses each model's own tokenizer and chat template with thinking disabled and greedy generation. Subject spans identify the actual query occurrence, even when a support prefix contains another occurrence of the same name.

For each selected decoder block it records:

- The block output at the final prompt token.
- The block output at the last query-subject token.
- The actual normalized input to the MLP.
- The actual input to the MLP down projection.
- Other prompt positions used as preservation anchors.

Qwen's MLP computes `down(SiLU(gate(x)) * up(x))` and adds that result to the residual stream. Its final model normalization follows the last decoder block. Consequently, a final-block output replacement is measured before that final normalization; using the last returned `hidden_states` entry would select a different quantity.

Two live correctness controls run for each model: replacing the last-block final-token state with its supported counterpart must reproduce the supported first-token logits exactly, and a zero additive intervention must reproduce the bare logits exactly. Hooks must be removed and weights must remain unchanged. These controls validate intervention mechanics, not generalization or successful weight editing.

## 3. Keep the two activation mechanisms distinct

### Affine representation transfer

For centered teacher/student calibration matrices, fit PCA bases `P_t`, `P_s`, then an orthogonal Procrustes map `R` in their retained coordinates. With row-vector convention:

`R = U V^T`, where `U Sigma V^T = (X_t P_t)^T (X_s P_s)`.

The full-state map is:

`map(h_t) = mu_s + scale * ((h_t - mu_t) P_t R) P_s^T`.

The retained-coordinate scale matches Frobenius norms. The default fills discarded student dimensions with their calibration mean. Difference vectors use only the linear part; means are never added to a difference. The requested rank is 256 and at least 257 joint-correct calibration cases are required. The actual pair supplied 344 source-matching calibration cases.

Teacher/student layer pairs are `(7,5)`, `(11,7)`, and `(15,11)`, with zero-based indices. Each mapped teacher subject state is tested as an explicit student subject-state replacement. A fact can supply a Plato-derived target only if both training eligibility prompts become correct.

### Student-space contextual targets

For each fact and candidate write layer, average the final-token difference between its four supported and bare student prompts:

`v_fact = mean(h_supported - h_bare)`.

Test adding this mean vector at the final prompt token, at doses 1.0 and 1.3, in blocks 11, 15, 19 and 23. An intervention executes once during prefill; it is not repeatedly injected during decoding.

For successful direct Plato swaps, also measure their downstream final-token effect and test that effect as a mean vector on all four writing prompts. It replaces a native contextual target only when it strictly improves that fact's training recovery. Otherwise the procedure explicitly retains the native target. This prevents an unhelpful teacher representation from being credited merely because it was included in a formula.

The two distinct write layers with the best causal training results proceed to compilation, with the best dose selected within each layer. Each hybrid configuration retains a matched native control. No target is compiled if all causal configurations fail to improve on the bare student.

## 4. Write separate keys and values into existing MLP units

Let `X` contain the actual MLP inputs at training query positions and `N` contain preservation inputs. The writer fits a separate key for each fact by ridge regression against one-hot fact labels. Other facts and preservation inputs supply negative examples.

Preservation inputs include final tokens from 128 calibration cases, 64 locality anchors and the retained same-subject controls. Additional forwards capture every nonfinal MLP input on the selected writing prompts, including subjects and chat delimiters. At most 4,096 nonfinal guard rows are used per layer, chosen by a deterministic uniform rule. Full captured data remain available.

Units are ranked by their observed anchor activation multiplied by their existing value-column norm. The lowest-impact units are repurposed. New gate and up rows contain the scaled fitted keys; their nonlinear activations provide a fact-selective trigger.

The value solve accounts for the original computation being removed. If `A_old C_old` is the selected units' original output and `A_new C_new` their new output, the desired addition `D` requires:

`A_new C_new approximately equals D + A_old C_old`.

On preservation rows, `D` is zero. Omitting the original-unit contribution would silently subtract existing behavior. New gate/up rows are rounded to BF16 before computing the features used in the value solve, and value columns are rounded afterward. Full-network generation remains the final check because a small NumPy feature simulation is not a bitwise CUDA emulator.

The fixed search uses key ridge values 0.001, 0.01 and 0.1, locality weights 1 and 10, and gate scale 5. There is one key unit per fact. The bounded design produces at most 24 compiler candidates. There is no arbitrary global norm cap after fitting. Such a cap previously destroyed most of the desired signal; measured efficacy and preservation now decide whether an edit is acceptable.

## 5. Validate actual weights, freeze, then test

Validation always restores the exact original matrices before applying a candidate. The model receives only the bare question; support text, gold labels, teacher states and intervention hooks are absent. Candidates with identical actual BF16 tensors are deduplicated.

A candidate qualifies only if it improves edit accuracy and causes zero individual regressions on the development locality and same-subject controls. Ranking then favors more correct edit answers, fewer changed outside answers, and deterministic layer/dose/ridge tie-breaks.

The selected weights, matched native weights, shuffled-value control, code, data, model revisions and sealed-data commitments are frozen before the final test. The shuffled control keeps the same keys and unit positions while deranging the fact-associated value targets. It tests the association between a fact and its value; it does not by itself prove a unique contribution from teacher hidden states.

The final behavior gate requires an edit gain over the base student, no net unrelated accuracy loss, no reused-control regression, a score above the shuffled control, and no more than a 5% relative perplexity increase on the small registered generic-text probe. Every regression is reported, including cases allowed by a net-loss criterion.

The language probe uses one eligible paragraph from each of 32 different WikiText-2 articles, with a separate set for validation and final testing. Each paragraph is limited to 256 tokens. Loss is measured on raw text without a chat template, weighted by the actual number of predicted tokens. This is not the full WikiText benchmark or a broad capability guarantee.

Finally, a standard complete student checkpoint is saved in the runtime's native key format. Every serialized tensor is checked, including tied-weight aliases. A new process reloads that checkpoint and reproduces every frozen selected-model test output without applying any edit. This is a persistence/reproducibility check on the same test, not a second independent accuracy result.

## Limits of the inference

The experiment can establish improved recall of a limited, audited set of associations under new phrasings. It cannot establish how much of the teacher's entire knowledge was transferred. The data may contain facts already present but difficult to retrieve in the smaller model. A successful native contextual target demonstrates teacher-supervised transfer through the student's own representation; direct hidden-state transfer requires separate evidence from the Plato branch. Finite preservation tests cannot guarantee that every other capability is unchanged.
