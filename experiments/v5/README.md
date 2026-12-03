# V5: sparse factual refinement in Qwen3.5-0.8B

This release contains the frozen evidence and a retrospective CPU audit of one V5 experiment. The selected patch answered **53 of 54 held-out factual prompts correctly (98.15%)**, compared with **8 of 54 (14.81%)** for the original student, under the original strict short-answer scorer. Those 54 prompts cover **18 previously selected associations**, each tested with two English prompts and one Spanish prompt. They are new wordings of trained associations, rather than a test of learning unseen facts.

The main manuscript is [the V5 paper](../../papers/v5/v5_paper.pdf), with [LaTeX source](../../papers/v5/main.tex). The exact evidence, audit, limitations, and reproduction instructions are linked below. No new GPU inference, retraining, or fresh-process V5 replay was certified while preparing this publication package.

## Recorded final results

| Arm | Edited facts, strict /54 | English /36 | Spanish /18 | Unrelated controls, strict /30 | Language-probe perplexity |
|---|---:|---:|---:|---:|---:|
| Original 0.8B student | 8 | 6 | 2 | 14 | 16.8048 |
| V3 patch | 24 | 22 | 2 | 14 | 17.4260 |
| V4 patch | 32 | 26 | 6 | 13 | 17.3804 |
| **V5, step 350** | **53** | **36** | **17** | **15** | **17.0519** |
| Original 4B comparison model | 42 | 31 | 11 | 28 | 8.9955 |

Source: [complete final predictions and counts](evidence/runs/final_results.json), independently rescored in [the CPU audit](analysis/derived/audit.json). The language probe uses 32 inherited WikiText paragraphs and 4,911 scored tokens. V5 perplexity is 1.47% above the original student. The 4B model remains substantially stronger on the unrelated controls and language probe; the table does not establish general superiority of the edited student.

All three saved candidates passed the validation gates. [The frozen selection](evidence/runs/frozen_selection.json) chose **step 350**, which scored 36/36 edited prompts and 18/24 controls on validation. The fixed rule ranks eligible candidates by edited accuracy, then control accuracy, then perplexity. All original candidate patches are included, so the selected result can be inspected alongside steps 100 and 200.

## What the experiment does

V5 replaces selected rows of the final-layer MLP's gate and up projections and the corresponding columns of its down projection. It uses 54 existing units, or 165,888 selected parameter positions; the selected BF16 patch changes 165,790 values relative to the original model. The model width is unchanged. Training uses 378 factual prompts, 146 ordinary question-answer anchors, and 64 raw-text anchor paragraphs. Captured states contain 1,126 edited answer-token positions and 4,199 anchor positions. [The protocol](evidence/protocol.json), [training data](evidence/training.json), [capture receipt](evidence/runs/capture_receipt.json), and [optimization record](evidence/runs/optimization.json) preserve the details.

The method initializes a keyed SiLU memory in the student's last layer and then refines the selected parameters with gradients against answer-token losses and preservation losses. The compiler cites Skianis and Likas, *Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models*, [arXiv:2611.26841v2](https://arxiv.org/abs/2611.26841v2). The exact implementation and its relationship to that work are described in the [methods audit](analysis/METHODS_AUDIT.md).

V5 does not train on direct teacher hidden states or teacher logits. Its teacher connection consists of the historical selection of this factual cohort and the final 4B comparison. The inherited `source_v3/experiment.json` includes `no_gradients: true`; that field describes the earlier V3 experiment. It does not describe the gradient-based V5 refinement.

## Evidence and analysis

| Location | Contents |
|---|---|
| [evidence/MANIFEST.json](evidence/MANIFEST.json) | Original and public SHA-256 hashes, byte lengths, and redaction records for every frozen file |
| [evidence/run_v5.py](evidence/run_v5.py) | Original V5 runner, preserved byte-for-byte |
| [evidence/build_v5_data.py](evidence/build_v5_data.py) | Original deterministic builder, preserved byte-for-byte |
| [evidence/training.json](evidence/training.json), [validation.json](evidence/validation.json), [sealed_test.json](evidence/sealed_test.json) | Exact frozen training, validation, and final cases |
| [evidence/runs](evidence/runs) | All raw predictions, selection, receipts, optimization trace, and three saved patches |
| [evidence/source_v3](evidence/source_v3) | Imported compiler/scorer/helpers and historical selection metadata |
| [evidence/source_v4](evidence/source_v4), [source_followup](evidence/source_followup) | Prior development inputs and answers used by the V5 builder |
| [analysis/derived](analysis/derived) | Recomputed counts, paired fact analysis, all 780 prediction records, failure review, and patch checks |
| [analysis/FACT_PROVENANCE.md](analysis/FACT_PROVENANCE.md) | Selected associations, primary factual sources, and interpretation caveats |
| [analysis/wikitext_attribution.json](analysis/wikitext_attribution.json) | Attribution for all 64 raw training anchors |
| [DEPENDENCIES.json](DEPENDENCIES.json) | Hash-locked V3/V4 repository files needed for reconstruction |

The 38 frozen evidence files include 30 exact original byte streams and eight files with narrowly documented path or GPU-identifier redactions. Numeric results, prompts, answers, scoring flags, source equations, model revisions, and patch arrays are unchanged. See [PROVENANCE.md](PROVENANCE.md) for the distinction between original and public checksums. The pre-existing top-level `protocol.json` and `aggregate_results.json` are retained unchanged.

## Run the CPU checks

From the repository root, using Python 3.10 or later:

```bash
python experiments/v5/check_integrity.py
python experiments/v5/analysis/audit_v5.py \
  --source experiments/v5/evidence \
  --out /tmp/v5-audit
```

The integrity checker uses only the Python standard library. The statistical audit also needs NumPy; it does not load a language model, invoke PyTorch, or require a GPU. It recomputes the original scorer from the stored outputs, verifies candidate selection and gates, checks exact prompt overlaps, and examines all three patches. Its resampling unit is the fact, preserving the three final prompts belonging to each association.

The [package verification receipt](analysis/PACKAGE_VALIDATION.json) records the checks actually performed for this release, including a byte-identical rebuild of all four generated input files in a new workspace and verification of every declared redaction against the originals.

For a separate, initially empty reproduction workspace:

```bash
python experiments/v5/prepare_reproduction.py \
  --destination /tmp/v5-reproduction \
  --dry-run
```

Remove `--dry-run` to copy the checked inputs and helpers. This step performs no downloads, training, or GPU execution. See [REPRODUCE.md](REPRODUCE.md) for model inputs, the CPU data-builder check, opt-in saved-patch replay, and full retraining.

## Interpretation limits

The strong result is restricted to short-answer recall of these selected associations. Earlier V3/V4 test prompts became development material for V5; the final V5 prompt strings have no exact overlap with its training, QA-anchor, or validation prompts. That distinction supports a claim about new wordings, while leaving the usual limitations of repeated development on the same facts. The inherited language probes were also used in earlier experiments.

There is one recorded training run, no seed replication, and no equal-data LoRA, full-finetuning, ROME, or MEMIT comparison. Fact-cluster bootstrap intervals describe sensitivity to resampling this small selected cohort, not uncertainty over future training runs or all possible facts. The 30 controls are small preservation checks. V5 retains all 14 controls passed by the base student, gains one, and loses one of V3's previously correct controls while gaining two.

The strict metric checks the entire normalized answer. For example, a correct calculation embedded in an expression can fail the requested short-answer format. Base and V5 both score 0/6 on the strict math subset, with identical raw answers; two of those six answers contain correct numeric results but extra text. The [manual math supplement](analysis/derived/math_control_review.csv) preserves this distinction without changing the original scores. The only edited-fact failure is a Spanish Khalji-dynasty capital prompt answered with “Bagdad.”

The cohort also includes a fictional character, Rocky Balboa, and historically nuanced capital/place labels. The [fact provenance notes](analysis/FACT_PROVENANCE.md) distinguish these cases. The package does not establish broad reasoning gains, general knowledge transfer, production readiness, or an independently reproduced GPU result.

## Data attribution and third-party terms

The factual cohort derives from `target_true` associations in **CounterFact**, released with Kevin Meng, David Bau, Alex Andonian and Yonatan Belinkov's *Locating and Editing Factual Associations in GPT* (NeurIPS 2022). The [authors' dataset](https://rome.baulab.info/data/dsets/counterfact.json), original record metadata, and [repository provenance](../../data/source_provenance.jsonl) are retained. The upstream ROME software is MIT-licensed, but a separate dataset-specific license for the independently hosted CounterFact JSON was not identified in the inspected sources. This release does not assert that the project's Apache-2.0 license relicenses third-party data. Wikidata's [CC0 policy](https://www.wikidata.org/wiki/Wikidata:Copyright) covers its structured data, not arbitrary prose linked from a record.

The 64 raw training anchors and the inherited language probes contain **WikiText-2** excerpts from Wikipedia. Credit **Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher**, and **Wikipedia contributors**. The pinned source is `Salesforce/wikitext`, `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Its [dataset card](https://huggingface.co/datasets/Salesforce/wikitext/raw/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists **CC BY-SA 3.0/GFDL** in metadata and **CC BY-SA 4.0** in prose. That upstream discrepancy is preserved, with references to [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), [GFDL 1.3](https://www.gnu.org/licenses/fdl-1.3.html), and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The inherited builders selected paragraphs and stripped surrounding whitespace. V5's 64 anchor strings are unchanged from [generic_fit.jsonl](../../data/generic_fit.jsonl); their titles, source rows, lookup links and text hashes are restored in the [attribution sidecar](analysis/wikitext_attribution.json). Keep that attribution, applicable license notices, share-alike terms, and transformation history with redistributed excerpts. See [the fitting manifest](../../data/generic_fit_manifest.json), [probe manifest](../../data/generic_manifest.json), and [complete third-party notes](analysis/THIRD_PARTY_NOTES.md).
