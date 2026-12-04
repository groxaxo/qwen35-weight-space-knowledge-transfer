# Can teacher activation targets improve free-form coding in Qwen3.5 V5?

Experiment report · 4 December 2026 (NZDT)

## Executive summary

A fresh activation study in the frozen Qwen3.5-4B teacher identified 256 candidate MLP channels during free-form Python coding. Suppressing them on 64 independent generation tasks reduced passing programs from **48 to 45**, a loss of **4.69 percentage points** with a paired 95% interval of **−4.69 to +14.06 points**. The group missed the prespecified confirmation rule.

On **250 fresh free-form coding tasks**, the V5 student with the newly localized teacher-feature adapter passed **94/250 (37.6%)**. Frozen V5 passed **98/250 (39.2%)**. The paired difference was **−1.6 points [−6.4, +3.2]**. The answer-only and shuffled-feature controls both scored higher than the MRI adapter. With the adapter detached, ordinary V5 reproduced all **84/84** saved preservation responses and its generic-text perplexity of **17.0519**.

The earlier marked A/B repair experiment produced a measurable effect. Its teacher ablation reduced accuracy by 15.0 points and the student transfer improved accuracy by 15.4 points over V5. Two later free-form tests, one reusing those channels and one finding new channels on free-form coding itself, did not establish a coding gain. The positive evidence is specific to the marked, forced-choice task.

![Three paired MRI vs V5 estimates. The marked A/B estimate is +15.4 points and its interval is above zero. The two free-form intervals include zero.](effects.png)

## Models, tasks, and evaluation

The teacher was frozen Qwen3.5-4B. The student was Qwen3.5-0.8B with the existing V5 factual edit. Fitting created separate coding adapters and left the original student checkpoint and factual edit frozen. The matched adapter arms use the same training examples, answer supervision, parameter budget and update schedule within an experiment. The aligned MRI arm adds selected teacher-channel targets. The shuffled arm disrupts the pairing between examples and teacher features. The answer-only arm uses the answer objective without activation supervision. [V5 project and checkpoint audit](../v5/README.md)

All tasks came from NVIDIA OpenCodeInstruct at revision `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d` (CC BY 4.0). The three final sets each contain 250 distinct source tasks. The two free-form sets each contain 125 Python function synthesis tasks and 125 unmarked repairs. Both require writing a full Python program without answer choices or a marked line. Split construction screened source and function identities and close prompt duplicates. Reference solutions were checked against unit tests, and repair mutations were verified to fail. The original experiments executed candidate code in a pinned, isolated CPU grader. The evidence audit also verified that no task ID was shared across the released benchmark stages. [OpenCodeInstruct dataset card](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) · [Data manifests and source hashes](evidence/receipts.json)

The unit of analysis is one source task. The free-form studies use one greedy generation per task and score pass@1. The A/B study scores both option orders and averages the paired changes within a task before resampling. All intervals below are percentile paired bootstrap intervals. Each constrained interval uses 12,000 draws and each free-form interval uses 16,000. The headline comparisons use each experiment’s own cohort and grading policy.

## Study 1 — Marked off-by-one repair

The teacher discovery phase used 80 tasks. It ranked signed activation–gradient scores for the correct-versus-incorrect answer margin at the final prompt token. The selected group had 64 channels per layer in teacher layers 19, 28, 30 and 31, using zero-based indexing. On 80 independent tasks with both option orders, the unmodified teacher passed 110/160 choices, selected mean replacement passed 86/160, and same-layer matched replacement passed 109/160. The baseline minus selected difference was **+15.0 points [9.38, 20.63]**. Matched minus selected was **+14.38 [8.75, 20.00]**. Restoring the original activations reproduced the original logits. The literal-label control stayed at 160/160, and the options-only control went from 88/160 to 89/160. Every exploratory single-layer interval included zero. [Teacher verdicts](evidence/constrained-confirm.csv) · [Channel indices and rescue receipt](evidence/receipts.json)

On 250 held-out repairs, both candidate repairs were executed and graded before the model comparison. All intended repairs passed and every off-by-one alternative failed at least one assertion. Scores below count 500 decisions across the two orders.

| Arm | Passing choices |
| --- | ---: |
| Frozen V5 | 250/500 (50.0%) |
| Answer-only adapter | 250/500 (50.0%) |
| Shuffled-feature adapter | 288/500 (57.6%) |
| Aligned MRI adapter | **327/500 (65.4%)** |
| Aligned adapter, bottleneck suppressed | 250/500 (50.0%) |
| Frozen 4B teacher | 323/500 (64.6%) |

The aligned MRI adapter gained **15.4 points [10.8, 19.8]** over V5 and answer-only training, and **7.8 [2.2, 13.2]** over shuffled activation targets. Suppressing the bias-free bottleneck reproduced V5's choices. Global activation of the adapter reduced factual recall from 53/54 to 0/54 and preservation controls from 15/30 to 1/30. Generic-text perplexity rose from 17.05 to 133.83. A fresh process reproduced all 500 specialist decisions and all 84 ordinary V5 responses using an explicit marked-repair entry point. [Final paired verdicts](evidence/constrained-final.csv) · [Scoped replay receipt](evidence/receipts.json)

## Study 2 — Reuse the marked-repair channels for free-form coding

The teacher scan recorded activation RMS across 294,912 channels at 2,880 sampled answer positions. The transfer reused the earlier constrained-repair group. On 48 independent free-form tasks, the teacher passed 20/48 with its original activations, 22/48 under selected suppression, and 19/48 under matched suppression. The selected group did not reproduce the earlier impairment. The adapter used student layers 14, 21, 22 and 23, 132 optimization updates, V5 preservation anchors, and an 8% per-token residual RMS cap. [Teacher verdicts](evidence/reuse-confirm.csv)

| Arm | Primary strict score | After common wrapper normalization |
| --- | ---: | ---: |
| Frozen V5 | 62/250 | 98/250 |
| Answer-only adapter | 62/250 | 97/250 |
| Shuffled-feature adapter | 63/250 | 96/250 |
| Reused MRI adapter | **64/250** | **100/250** |
| Frozen 4B teacher | 117/250 | 184/250 |

On strict scoring the MRI difference was **+0.8 points [−2.8, +4.4]** versus V5, **+0.8 [−2.4, +4.0]** versus answer-only and **+0.4 [−2.8, +3.6]** versus shuffled features. A secondary check removed optional fences, demonstration prints, and main guards before running the same tests. The paired MRI difference versus V5 stayed at **+0.8 [−3.6, +5.2]**. Ordinary V5 matched all 84 saved outputs and its exact perplexity. With the MRI adapter enabled globally, the scores were 53/54 facts and 15/30 controls, with one newly missed control and one recovery. Perplexity rose by 1.30% to 17.2741. [Strict verdicts](evidence/reuse-final-strict.csv) · [Normalized verdicts](evidence/reuse-final-normalized.csv)

## Study 3 — Localize the teacher during free-form coding

### Localization and causal confirmation

The study used separate balanced cohorts for calibration (48), gradient discovery (64), candidate screening (24), confirmation (64), student fitting (120), and final evaluation (250). Calibration measured means and variances for all 294,912 MLP channels (32 layers × 9,216 channels). For each discovery case, the frozen teacher was given the coding prompt and a matched copy prompt. The reference answer tokens were the same across the pair. The analysis sampled 24 answer positions and estimated signed attribution from the gradient of reference next-token likelihood times the difference from the channel’s calibration mean. Each example was scaled by its mean absolute attribution.

The coding-only and coding-minus-copy rankings each yielded 256-channel groups, with 64 channels in each of four layers. In the 24-task executable screen the base teacher passed 16, suppressing the coding-only group passed 15, and suppressing the coding-minus-copy group passed 16. The prespecified rule picked the larger drop. The coding-only choice selected teacher layers **27, 29, 30, and 31**, with six channel pairs in common with Study 1. [Screen verdicts](evidence/localized-screen.csv) · [Exact selected and matched groups](evidence/receipts.json)

On the independent confirmation cohort, mean replacement targeted the final prompt position and every generated position. Matched suppression used disjoint channels in the same layers, chosen by estimated output energy. The control-to-selected energy ratios ranged from 0.89 to 1.25 by layer. The protocol required a drop of at least 5 points versus baseline and strictly positive lower 95% limits versus both baseline and matched ablation.

| Teacher intervention | Passing programs |
| --- | ---: |
| Original teacher | 48/64 |
| Selected channels replaced by calibration means | 45/64 |
| Matched channels replaced by calibration means | 51/64 |

The baseline-to-selected drop was **4.69 points [−4.69, +14.06]**. The matched-to-selected gap was **9.38 [0.00, +20.31]**. The group missed the decision rule, so the transfer ran as a diagnostic. [Confirmation verdicts](evidence/localized-confirm.csv)

### Diagnostic transfer and final test

The transfer matched teacher layers 27, 29, 30 and 31 to student layers 20, 21, 22 and 23. Each adapter had 524,288 trainable parameters. The three arms used the same 132 optimizer steps and 8% residual RMS cap, plus an anchor objective to limit changes to ordinary V5 output distributions. The aligned arm learned from 24 reference answer positions. Shuffled targets came from other tasks in the same family. The adapters were frozen and a 20-prompt ordinary V5 development replay passed before final evaluation. The GPU study used up to two RTX 3090s concurrently.

All five final arms used greedy decoding with a 320-token limit, shared length-sorted generation batches, and the same wrapper normalization before unit tests.

| Arm | Synthesis | Unmarked repair | Total |
| --- | ---: | ---: | ---: |
| Frozen V5 | 39/125 | 59/125 | 98/250 (39.2%) |
| Answer-only adapter | 42/125 | 62/125 | 104/250 (41.6%) |
| Shuffled-feature adapter | 44/125 | 58/125 | 102/250 (40.8%) |
| Newly localized MRI adapter | 37/125 | 57/125 | **94/250 (37.6%)** |
| Frozen 4B teacher | 81/125 | 101/125 | 182/250 (72.8%) |

| Paired MRI comparison | Difference in percentage points | 95% interval | MRI-only passes | Comparator-only passes |
| --- | ---: | ---: | ---: | ---: |
| vs. frozen V5 | −1.6 | [−6.4, +3.2] | 18 | 22 |
| vs. answer-only | −4.0 | [−8.0, 0.0] | 8 | 18 |
| vs. shuffled features | −3.2 | [−7.2, +0.8] | 9 | 17 |
| vs. frozen 4B teacher | −35.2 | [−42.0, −28.4] | 9 | 97 |

The data provide no reliable positive effect for the newly localized transfer. The answer-only adapter scored highest among the V5 arms on this cohort. The study's primary comparisons test the MRI arm. [Final paired verdicts](evidence/localized-final.csv) · [Frozen adapter digests](evidence/receipts.json)

### Ordinary V5 and the global stress test

Ordinary V5 calls use the base V5 checkpoint and its existing factual patch, with the experiment-specific adapter detached. A fresh replay matched all 84 legacy responses and the baseline perplexity of **17.051895771928596**. The same run separately applied each adapter at all token positions.

| V5 route or adapter | Legacy facts | Legacy controls | Individual baseline controls lost | Generic-text perplexity |
| --- | ---: | ---: | ---: | ---: |
| Ordinary V5 | 53/54 | 15/30 | 0 | 17.0519 |
| MRI globally active | 53/54 | 14/30 | 1 | 17.2463 (+1.14%) |
| Answer-only globally active | 53/54 | 14/30 | 2 | 17.2934 (+1.42%) |
| Shuffled globally active | 52/54 | 14/30 | 1 | 17.4843 (+2.54%) |

The globally enabled MRI branch met the study's preservation tolerance and lost one previously correct control. The detached replay is the direct evidence for preserving ordinary V5 on the recorded suite. [Preservation and replay receipts](evidence/receipts.json)

## Limits of the evidence

- Mean replacement tests a joint intervention under a particular scoring and decoding setup. The estimated effect depends on the affected layer, token positions, and channel interactions. The study did not identify the causal effect of each of the 256 channels.
- The free-form candidate screen compared two rankings on 24 tasks. A one-task difference selected the winner. The separate 64-task confirmation and the imperfect energy matching limit the precision of the causal estimate.
- The teacher gradients use verified reference tokens as a scoring trajectory. Generated programs follow the teacher's own trajectories, which can diverge from the reference. The learner received selected teacher-channel targets through new student adapters. The experiment did not establish a one-to-one neuron correspondence between models.
- The free-form evaluations cover Python synthesis and unmarked boundary-repair tasks under greedy decoding. The two grading policies and distinct cohorts prevent direct comparisons of absolute scores across studies. The confidence intervals describe paired case-level variation for the frozen model runs. They do not capture variation across training seeds, datasets, or model families.
- The held-out cases were excluded from study fitting and selection. Model pretraining exposure is unknown. Exact replay on 84 outputs and one generic-text perplexity probe is a limited preservation check.

## Audit from the public evidence

The eight CSVs preserve pass/fail flags in the recorded case order. Cases use numbered IDs local to each cohort. `kind` identifies program synthesis or repair. `order` is the first or second A/B ordering of the same task. For bootstrap compatibility the CSV preserves original row order. Separate hashes identify the retained source evidence and adapter files. The public files omit task text, raw generations, executable test payloads, tensors, and the private live telemetry service. The public audit can recompute results from frozen scoring outcomes. Running generation, checking test outcomes from source, or independently replaying ordinary V5 requires the retained original artifacts.

From this directory with Python and NumPy 1.26.4, run:

```sh
python verify.py
```

The verifier recomputes final scores, subtype counts, paired intervals, and discordant task counts from the CSVs. It also checks teacher confirmation, the screening choice, and the six-channel overlap. The published preservation receipts record the original inference checks. [Verifier](verify.py) · [Evidence and provenance](evidence/receipts.json)

AI assistance was used in experiment implementation, analysis, and report preparation.
