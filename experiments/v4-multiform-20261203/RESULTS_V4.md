# V4 multiform knowledge-editing retry (2026-12-03)

**Verdict: diagnostic improvement on development validation; no improvement on the sealed final test. Do not promote the v4 patch. Keep the published v3 Qwen3.5-0.8B checkpoint.**

## Objective

Test whether augmenting the existing fact-keyed Weight-Space Programming writer with different writing prompts—including English record-style, English natural questions, and Spanish—improves generalization of 18 previously verified factual edits. Qwen3.5-4B remains the reference teacher; Qwen3.5-0.8B is the edited student. The experiment uses a single 12 GB NVIDIA RTX 3060 in BF16, and the model checkpoints run sequentially.

This v4 study does **not** establish broad teacher→student knowledge transfer. As in the earlier experiment, the Plato-style cross-model swaps did not supply an eligible writing target. V4's changes operate in the student's own activation and weight space.

## Root-cause hypothesis

The v3 checkpoint scored 47/54 on its original held-out paraphrases, but a later independently executed **98-question diagnostic suite** scored 29/54 on new phrasings of the same 18 facts (original student: 11/54; 4B teacher: 41/54). The split by prompt form exposed heavy sensitivity: v3 got 6/18 on new English record-style queries, 13/18 on natural English, and 10/18 on Spanish.

V4 tests whether learning activations from multiple prompt forms and allowing multiple keyed units per fact can improve consistency without excessive collateral effects. The original 98-question suite was designated *development material* after it was observed. No final v4 selection was based on the new sealed test.

## Method and patch

1. Freeze separate development validation (36 newly worded fact questions, 44 reused preservation questions) and final test (54 newly worded fact questions, 38 independent preservation questions), with exact prompt-disjointness checks.
2. Reuse 72 immutable original writing rows and 18 selected audited fact associations.
3. Probe **54 new developmental prompts** (18 facts × three styles), each with a verified supporting factual statement. The student answered all 54 supported prompts correctly. A causal test that directly added the measured final-block state difference succeeded on **38/54**, so only those 38 were admitted as additional writing rows.
4. Refit the closed-form fact-keyed MLP writer using **110 total rows**, original anchors and BF16-realizable gate/up/down values. Five frozen candidates tested one, two or three units per fact, a more conservative two-unit writer, and a fact-averaged two-unit target.
5. Run validation against the original student, v3 checkpoint and every v4 candidate. Apply the 5% generic-language perplexity ceiling, no net control loss relative to v3, and a strict recall improvement rule.
6. Freeze the single winning patch before opening the separate final test. Reuse the same greedy, non-thinking 32-token text-inference setting for all models.

**Selected v4 artifact:** `candidates/v4_multiform_1unit.npz`. It modifies **55,255 BF16 parameter entries** in the last decoder block's gate/up/down MLP matrices and does not alter model architecture. The source student checkpoint is not overwritten.

## Validation results

| Candidate | Fact recall /36 | Preservation /44 | Generic perplexity | Result |
|:--|--:|--:|--:|:--|
| Original 0.8B | 4 | 18 | **18.3975** | Baseline |
| Published v3 | 9 | 16 | 19.1264 | Previous edit |
| V4 multiform, 1 unit/fact | **13** | 16 | 19.1716 | Selected by frozen development rules |
| V4 multiform, 2 units/fact | 10 | 15 | 19.4275 | Fails locality and 5% perplexity |
| V4 multiform, 3 units/fact | 10 | 15 | 20.0549 | Fails locality and 5% perplexity |
| V4 conservative, 2 units/fact | 9 | 15 | 18.9806 | No recall gain, locality loss |
| V4 fact-mean, 2 units/fact | 10 | 15 | 19.4582 | Fails locality and 5% perplexity |

The selected variant gained four validation prompts versus v3 and tied v3's aggregate preserved count. **It did change one previously correct v3 preservation response**; the registered guard allowed at most two individual losses without net decline. Generic perplexity was 4.21% above original, below the 5% limit.

## Independently frozen final evaluation

The 92-question test was accessed only after selection. There were 18 edited facts × three distinct wordings (36 English, 18 Spanish), 24 unrelated factual controls, eight math questions, and six Python-expression questions.

| Final | Original 0.8B | Published v3 | V4 selected | 4B teacher |
|:--|--:|--:|--:|--:|
| English fact questions /36 | 6 | 21 | **22** | **28** |
| Spanish fact questions /18 | 2 | **6** | 4 | **12** |
| **Total edited-fact questions /54** | 8 | **27** | 26 | **40** |
| Unrelated facts /24 | **20** | 19 | **20** | **22** |
| Math /8 | 1 | 1 | 1 | **7** |
| Python expressions /6 | 0 | 0 | 0 | **6** |
| **All preservation /38** | **21** | 20 | **21** | **35** |
| Generic-text perplexity | **16.8016** | 17.4350 | 17.3815 | 8.9887 |

V4 produced a small positive change in English and a small negative change in Spanish, for **−1/54 net change relative to v3**. Its perplexity ratio was approximately 1.0345 relative to the unedited student, passing the 5% guard. The net one-question difference is not evidence of a meaningful generalization gain.

Examples of matched, unedited source labels and verified changes:

- **Recovered relative to v3:** Gilbert Stuart's city of death, `Boston`, on a database-field test.
- **Regressed relative to v3:** Lebanon's capital, `Beirut`, in Spanish; v4 incorrectly generated `Beja`.
- **Regressed relative to v3:** Alexander Afanasyev's place of death, `Moscow`, in Spanish; v4 did not return the target city.

Individual predictions are preserved in `final_results.json`, and the paired changes in `FINAL_REPORT.json`.

## Integrity, causal claims and limitations

- The test is a **prompt-generalization study on 18 previously selected fact associations**, not 54 independent new facts or a whole-model transfer benchmark.
- Both models and versions were tested independently with no teacher, reference context or activation hooks during final student generation.
- Target augmentation required a positive causal activation probe; failure cases were retained as negative evidence.
- The score uses bounded aliases for fact answers and deliberately strict exact-answer evaluation on preservation controls. Correct explanations with extra text can be underscored; all raw answers are included for inspection.
- Training did not use the sealed v4 test and no v4 weights were installed into production or used to overwrite v3.
- The original generic-text probe was reused to measure relative degradation. It is a small sample, not a replacement for broad multilingual, reasoning or coding benchmarks.
- V4 validation selection overfit its particular development sample: 13/36 versus 9/36 became 26/54 versus 27/54 on the final test. That is the main scientific finding.

## Research sources

- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) — cross-model representation mapping and subject-token key swaps.
- [Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/abs/2611.26841) — writing context-induced effects into model weights and documented wording sensitivity.
- [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) official model pages.

**Decision:** Preserve published v3 as the default, retain the v4 sparse patch only for research and comparative testing, and do not claim successful improvement from the revision. A larger, diversified teacher–student training study would be a different experiment, not a validated result of this one.
