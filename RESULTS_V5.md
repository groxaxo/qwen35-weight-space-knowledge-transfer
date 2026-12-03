# V5: audited sparse factual-recall editing

**The retained V5 run succeeds on its limited, registered objective:** it improves strict short-answer recall of 18 selected associations on new phrasings and passes its specified preservation gate. It does not demonstrate direct teacher-state transplantation, general reasoning transfer, or SWE-bench performance.

The experiment ran on one NVIDIA RTX 3090 on 3 December 2026 (NZDT). This publication adds a retrospective CPU audit and research paper on 4 December. No new model training or inference is claimed.

**[Read the full paper](papers/v5/v5_paper.pdf)** · **[Inspect the complete evidence](experiments/v5/README.md)** · **[Reproduce the audit](experiments/v5/REPRODUCE.md)**

## Final comparison on the same V5 questions

| Model | Edited questions | English | Spanish | Associations correct on all three phrasings | Controls | Generic-text PPL |
|---|---:|---:|---:|---:|---:|---:|
| Original 0.8B | 8/54 (14.81%) | 6/36 | 2/18 | 1/18 | 14/30 | 16.8048 |
| V3 | 24/54 (44.44%) | 22/36 | 2/18 | 2/18 | 14/30 | 17.4260 |
| V4 | 32/54 (59.26%) | 26/36 | 6/18 | 3/18 | 13/30 | 17.3804 |
| **V5, step 350** | **53/54 (98.15%)** | **36/36** | **17/18** | **17/18** | **15/30** | **17.0519** |
| Reference 4B | 42/54 (77.78%) | 31/36 | 11/18 | 10/18 | 28/30 | 8.9955 |

The 54 questions are three phrasings of each of 18 previously selected associations. They are not 54 independent facts. The cohort includes ten deathplaces, three birthplaces, and five capitals, including one fictional association for Rocky Balboa.

V5 has 45 paired gains and zero losses against base on the edited questions, a gain of **83.33 percentage points**. It gains 29 against V3 and 21 against V4 without losing an edited answer either model passed. Compared with the 4B reference, V5 gains 12 and loses one; this is a targeted adaptation comparison, not overall student superiority.

The only V5 edited failure is the Spanish Khalji-dynasty capital question: the answer is **Bagdad**, while the frozen aliases cover Delhi and historical Siri/Kilokhari variants. Associative interference is a hypothesis, not an established explanation.

## What the method actually does

V5 uses the original student's own cached final-layer states, output head and canonical answer tokens. A WSP-inspired compiler initializes 54 existing MLP units in layer 23; sparse AdamW optimization then refines selected gate rows, up rows and down columns.

- 378 factual training prompts: 288 English and 90 Spanish, or 21 per association.
- 146 QA preservation prompts and 64 raw-text preservation paragraphs.
- 1,126 supervised next-token states and 4,199 preservation states.
- 165,888 selected scalar positions; 165,790 changed BF16 entries reported by the original run.
- Loss: answer-token cross-entropy + 4 × KL(base || edited anchors) + 12 × relative hidden-state mean-square drift.
- 350 optimization updates; candidate checkpoints at 100, 200 and 350.
- Greedy decoding, thinking disabled, maximum 32 output tokens, strict normalized short-answer scoring.

The teacher is loaded **after** final student evaluation and provides no hidden states or logits to the V5 optimizer. Historical teacher-based cohort selection is distinct from direct teacher-state transfer. V5 is gradient-based refinement, and Spanish is explicitly trained.

## Why step 350 was selected

| Candidate | Validation edited | Validation controls | PPL/base ratio | Eligible |
|---|---:|---:|---:|---|
| Step 100 | 30/36 | 17/24 | 1.01975 | Yes |
| Step 200 | 36/36 | 17/24 | 1.01671 | Yes |
| Step 350 | 36/36 | 18/24 | 1.01665 | Yes |

Step 350 ties step 200 on factual recall and wins on preservation before perplexity enters the tie-break. Eligibility requires more edited answers than V3, at least V3's total control accuracy, at most two individual V3-control losses, and PPL no more than 1.05 times base. The final gate passes under the same mixed-reference criteria.

## What preservation means here

Relative to **base**, V5 retains all 14 originally correct controls, gains one Python set-cardinality answer, and shares 15 failures. Relative to **V3**, it gains oxygen and tendon controls but loses the Pacific-ocean question, reverting to base's incorrect Atlantic answer. Some differences involve formatting rather than knowledge.

V5's strict control categories are 12/18 factual, 0/6 math and 3/6 Python. **Base and V5 outputs are identical on all six math questions.** Two contain the correct numeric result in extra text, three give a wrong number, and one stops mid-solution. The frozen 0/6 is retained, but it does not establish absence of arithmetic knowledge or math degradation.

The final language probe has **32 paragraphs and 4,911 predicted tokens**, reused from earlier versions. PPL rises **1.4704%** over base; mean negative-log-likelihood rises **0.014597 nats/token**. This meets the 5% cap but does not establish broad capability preservation. Paragraph-level losses were not retained for uncertainty analysis.

## Statistical interpretation

A paired bootstrap resamples the 18 associations while preserving each association's three test phrasings. With 100,000 draws, V5-minus-base has a descriptive 95% percentile range of **+68.52 to +96.30 percentage points**; V5 accuracy ranges from **94.44% to 100.00%**.

These are resampling-sensitivity summaries for a selected cohort, not confidence about unseen facts, new templates or training-seed variation. Treating 54 correlated phrasings as 54 independent knowledge items would overstate the evidence.

## Audit and reproducibility

The public CPU audit:

- Re-executes the original isolated scoring functions on **all 780 saved predictions**, then rebuilds aggregate counts and gates.
- Confirms candidate ranking and the selected step-350 hash.
- Checks exact and normalized prompt overlap; none is found between the new V5 splits.
- Verifies all three NPZ hashes, dimensions, finite values and BF16 representability.
- Verifies 38 evidence files and 21 repository dependencies.
- Rebuilds all four original V5 data/protocol files byte-for-byte in a new workspace.

The selected patch SHA-256 is:

    d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960

No fresh-process V5 inference replay or retraining was performed for this publication. The changed-entry count is retained from the original receipt rather than newly subtracted from full base tensors. Historical V3 replay results must not be attributed to V5.

## Scientific limits and next decisive comparisons

Historical V3/V4 test questions became V5 training material. The new strings are disjoint, but the same associations and shared templates remain. The generic probe is also reused. There is one retained seed, a small selected cohort, no full-model replay receipt, and no controlled time/VRAM/energy measurements.

V5 lacks initialization-only, zero-delta refinement, matched conventional tuning, randomized-unit and loss-term ablations. Consequently its results support the complete pipeline's observed effect, not a causal claim that WSP initialization is necessary or superior.

The paper proposes matched initialization/refinement arms and genuinely new evaluation cohorts. These are proposed follow-up experiments, not completed V5 results.

## Publication status

The full manuscript, references, figures, source ZIP, citation metadata and reproducibility artifacts are public research materials. **No arXiv ID, DOI, peer-reviewed acceptance or broader benchmark result is claimed.** See the [submission record](papers/v5/ARXIV_SUBMISSION.md) for the current arXiv status.

[Original aggregate receipt](experiments/v5/aggregate_results.json) · [Original protocol](experiments/v5/protocol.json) · [Methods audit](experiments/v5/analysis/METHODS_AUDIT.md) · [Statistical audit](experiments/v5/analysis/STATISTICAL_AUDIT.md)
