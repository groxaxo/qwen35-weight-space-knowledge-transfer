# Qwen3.5 Weight-Space Factual Editing

## Qwen3.5-9B V28 reasoning and activation transfer

On 240 freshly generated reasoning problems, three-attempt voting raised frozen 9B from **141/240 to 166/240** with the structured prompt. The **+10.4 percentage point** gain had a paired 95% interval of **+6.7 to +14.6** points. The same vote added two correct answers on 200 BIG-Bench Hard questions and missed the replication rule. Aligned V23 scored below frozen 9B under the same prompt on both panels and missed the neuronal-transfer criteria. The release includes all 4,400 raw generations, the four evaluated adapter files, and a CPU verifier. [Study and reproduction](experiments/qwen35-9b-v28/README.md) · [Full results](experiments/qwen35-9b-v28/RESULTS.md)

## Qwen3.5-9B V26 calculator-assisted reasoning

The V21 calculator candidate solved **80/200** hard pilot problems at **2,048 generated tokens** per problem. Direct frozen 9B solved **72/200** and direct V21 solved **60/200**. In the independent check it scored **74/200** versus **73/200** for frozen 9B with the certificate prompt. The +0.5-point difference missed the promotion gate. [Independent test](experiments/qwen35-9b-v26/CONFIRMATION.md) [Report, runnable route, and verification](experiments/qwen35-9b-v26/README.md)

## Qwen3.5-9B V20 reasoning adapter

V20 solved 224/384 held-out problems with verified-step supervision, compared with 89/384 for the matched answer-only control. On the harder reasoning subset V20 solved 6/96 versus 8/96 for frozen 9B. [Full report, code and raw verdicts](experiments/qwen35-9b-v20/README.md) · [Trained weights](https://huggingface.co/groxaxo/Qwen3.5-9B-V20-Reasoning-Adapter)

## Qwen3.5-9B coding adapter and Qwen4 activation transfer

The 9B study compares answer-only, activation-supervised and shuffled-control adapters across a 250-task pilot, a 40,000-task paired comparison and a 400-task width sweep. The selected 64-channel answer-only adapter solved 66/100 coding tasks versus 55/100 for frozen 9B. [Report and reproduction code](experiments/qwen35-9b-adapter-study/README.md) · [Trained weights](https://huggingface.co/groxaxo/Qwen3.5-9B-Answer-Only-Coding-Adapter)

## Coding-neuron MRI studies

The newly localized teacher-feature adapter passed **94/250** free-form Python tasks, compared with **98/250** for frozen V5. The paired difference was **−1.6 percentage points** (95% interval −6.4 to +3.2). Teacher suppression missed its independent confirmation gate. Ordinary V5 reproduced all 84 saved preservation outputs with the adapter detached.

The broader report includes the positive marked A/B repair result, both free-form studies, per-task verdicts, and a CPU verification script. [Read the coding-neuron MRI report](experiments/coding-neuron-mri-20261204/README.md)

## Audited V5 paper and full evidence

**V5 improved strict short-answer recall from 8/54 to 53/54 on new phrasings of 18 selected associations.** It edits a small part of the final MLP using a WSP-inspired initialization followed by supervised gradient refinement. English and Spanish were both trained. This is a bounded factual-editing result; direct teacher-state transfer, general reasoning gains, and broad capability preservation remain unproven.

| V5 final evaluation | Original 0.8B | V5 | Reference 4B |
|---|---:|---:|---:|
| Selected associations, 54 phrasings | 8/54 | **53/54** | 42/54 |
| Associations correct on all 3 phrasings | 1/18 | **17/18** | 10/18 |
| Preservation questions | 14/30 | 15/30 | 28/30 |
| Generic-text perplexity, reused small probe | 16.8048 | 17.0519 (+1.47%) | 8.9955 |

The retrospective audit reproduced **all 780 saved prediction scores**, checkpoint-selection calculations, and relevant hashes. V5 retained every control the original student answered correctly, while losing one control relative to V3. This is one retained run; the audit did not rerun model inference. The strict 0/6 math score includes two numerically correct but verbose answers, and base/V5 outputs were identical on all six math questions.

- **[Research paper (PDF)](papers/v5/v5_paper.pdf)** — method, equations, results, statistical analysis, limitations, related work and appendices.
- **[arXiv source package](papers/v5/v5_arxiv_source.zip)** and [submission status](papers/v5/ARXIV_SUBMISSION.md).
- **[V5 evidence and reproducibility](experiments/v5/README.md)** — source, training/evaluation inputs, raw predictions, all three sparse patches, provenance and CPU audit.
- **[Detailed V5 findings](RESULTS_V5.md)** and [citation metadata](CITATION.cff).

Author: **Facundo Vladimir Jagodnik**, Independent Researcher, Auckland, New Zealand. The manuscript is a public research preprint; no arXiv identifier or peer-reviewed acceptance is claimed.

## Historical V3 experiment

Public experimental code and evidence for a **bounded factual-recall weight-editing study** combining causal intervention checks inspired by [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) with weight-writing experiments adapted from [Weight-Space Programming](https://arxiv.org/html/2611.26841v2).

**Result:** the edited Qwen3.5-0.8B answered **47/54 (87.0%)** held-out phrasings of 18 selected facts, versus **2/54 (3.7%)** for the original student. The best candidate passed the registered language-preservation threshold (+3.77% relative perplexity on a small probe), but there were **three individual regressions** in the unrelated-question set.

| Frozen test | Original student | Edited student |
|:--|--:|--:|
| Selected facts (18 × 3 held-out phrasings) | 2/54 | 47/54 |
| Unrelated questions | 41/128 | 46/128 |
| Reused same-subject controls (mostly spelling) | 18/18 | 18/18 |
| Entire 200-output replay in fresh processes | — | 200/200 exact |

**Important attribution:** teacher→student hidden-state swaps did not pass the activation gates. The final successful patch was produced by student-space contextual residuals and a corrected MLP weight writer; it is **not evidence of wholesale 4B-to-0.8B knowledge distillation**, general reasoning transfer, or broad ability preservation.

## New: v4 prompt-generalization retry (December 3, 2026)

We reworked the writer to use English and Spanish prompt formats, compiled five candidates, and ran a separately frozen final evaluation. V4 did not improve on published v3: 26/54 selected-fact answers for v4 versus 27/54 for v3, compared with 8/54 for the original student. The unrelated-fact score was 20/24 for v4 and 19/24 for v3. This was the historical V4 verdict; the later V5 evaluation and its narrower promotion criteria are documented above.

[Read the v4 experiment, code and negative results](experiments/v4-multiform-20261203/RESULTS_V4.md). All candidate patches and raw predictions are included.

## Where to begin

- [Measured results, failures and regressions](RESULTS.md)
- [Full algorithm and experimental controls](METHOD_REVISED.md)
- [Frozen configuration and model revisions](experiment.json)
- [Factual dataset provenance](data/MANIFEST.json) and [WikiText attribution](data/generic_manifest.json)
- [Causal intervention results](runs/oracle_results.json)
- [Selection/validation results](runs/validation_results.json) and [sealed test outputs](runs/test_results.json)
- [Final promotion and fresh-checkpoint receipts](runs/promotion.json) and [runs/export_replay.json](runs/export_replay.json)
- [Learned compact weight patch files](runs/memories/)
- [Reproducibility and public-copy caveats](PUBLICATION_NOTES.md)

**Model weights:** the 1.5–1.7 GB exported checkpoints and original pretrained weights are **not in Git**. Reconstruct using the official pinned Qwen checkpoints and included sparse edit artifacts, or use the retained exported checkpoints on the experiment host. No Qwen checkpoints or private credentials are embedded here.

**Research scope:** this was a small selected factual-recall study, not a broad benchmark of the teacher, coding, multilingual reasoning, or multimodal capabilities. Dataset aliases, ambiguous-case exclusions, and the unsuccessful earlier iteration are retained for scrutiny.

---

## Original technical experiment instructions

This is a reproducible research experiment on a local `.54` machine. It evaluates whether selected, independently checked facts that the 4B model recalls can be made easier for the 0.8B model to recall through edits to existing MLP weights. See `RESULTS.md` for the measured verdict and `METHOD_REVISED.md` for the algorithm and its limits.

The final model, when exported, answers ordinary prompts. Inference does not load the teacher, fact dataset, activation maps, memory NPZ files, retrieval index, or intervention hooks. This is a bounded factual-recall experiment; it does not establish broad compression of the teacher's knowledge or reasoning.

## Machine and model identities

Experiment directory:

```text
/example/work/qwen35-transfer-v3-20261203
```

Tested Python environment:

```text
/example/work/weight-space-programming-20261106/.venv-train/bin/python
```

The experiment used one RTX 3060 with 12 GB VRAM, BF16, PyTorch 2.11.0+cu130 and Transformers 5.22.1. It runs the teacher and student sequentially. Exact model-file hashes are recorded in `runs/preflight.json` and checked again at completion.

| Role | Official model | Immutable revision |
|---|---|---|
| Teacher | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Student | `Qwen/Qwen3.5-0.8B` | `2fc06364715b967f1860aea9cf38778875588b17` |

The original model files remain in `/example/work/qwen35-plato-wsp-hybrid-20261202/models/`. The failed v2 development round is preserved at `/example/work/qwen35-transfer-revised-20261203`; its final test remained sealed. The original earlier experiment is also preserved separately.

## Use the complete text checkpoint

After checking the measured status in `runs/promotion.json`, ordinary text inference on `.54` can use the same temporary service guard to free VRAM and restore the original services afterward:

```bash
cd /example/work/qwen35-transfer-v3-20261203
/example/work/weight-space-programming-20261106/.venv-train/bin/python infer.py \
  --model /example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_transfer \
  --prompt "Where did Reynaldo Hahn die?"
```

If the original GPU services are running, prefix that inference invocation with the guard:

```bash
cd /example/work/qwen35-transfer-v3-20261203
QWEN_RUN_PY=/example/work/weight-space-programming-20261106/.venv-train/bin/python
"$QWEN_RUN_PY" service_window.py --seconds 180 -- "$QWEN_RUN_PY" infer.py \
  --model /example/work/qwen35-transfer-v3-20261203/exports/qwen35_08b_revised_transfer \
  --prompt "Where did Reynaldo Hahn die?" --max-new-tokens 32
```

`infer.py` only loads the tokenizer and complete checkpoint through Transformers. Its default generation budget is 128 tokens; the registered evaluation uses greedy decoding with 32 new tokens and thinking disabled. Changes to prompting, thinking, sampling, precision or serving software require their own checks.

The experiment does not replace any production service. The exported model is a separate artifact. If a full official-format checkpoint is also delivered, its separate export/replay receipts describe exactly what was preserved and tested; unchanged vision tensors do not establish unchanged image-task accuracy.

## Inspect the evidence

| File | Meaning |
|---|---|
| `experiment.json` | Upstream layers, doses, rank, compiler grid and model revisions |
| `refinement_protocol.json` | Prospective v3 anchor/dose ablation and validation preservation rule |
| `runs/generic_fit_anchors.json` | Raw-text fitting capture, distinct article sources and unchanged-weight proof |
| `data/MANIFEST.json` | Dataset provenance, split hashes and commitments to withheld files |
| `runs/fact_audit.json` | Independent source checks and excluded ambiguous cases |
| `data/evaluation_aliases.json` | Aliases and exclusions registered before validation |
| `runs/smoke_teacher.json`, `runs/smoke_student.json` | Live intervention mechanics and zero-change controls |
| `runs/training_selection.json` | Audited fact cohort and joint-correct calibration IDs |
| `runs/oracle_results.json` | Causal activation tests, including unsuccessful Plato swaps |
| `runs/candidates.json` | Compiled candidates and sparse memory artifact hashes |
| `runs/validation_results.json` | Every development prediction and candidate comparison |
| `runs/selection.json` | Frozen winner, controls, actual weight hashes and source contracts |
| `runs/test_started.json` | Receipt authorizing the first read of withheld evaluation data |
| `runs/test_results.json` | All final predictions, regressions and preservation checks |
| `runs/export.json` | Complete text checkpoint inventory and exact tensor checks |
| `runs/export_replay.json` | Fresh-process replay of the exported model |
| `runs/promotion.json` | Combined behavioral and persistence verdict for the registered scope |

Final accuracy must be read alongside the fact count: three questions about the same fact are three phrasings, not three independent facts. The same-subject controls were also used during development. The WikiText preservation probe is a small paragraph sample, not the full benchmark.

## Reproduce the stages

The original run is immutable after selection. Do not edit its code, labels, configuration or frozen artifacts and then reuse its caches. For a new experiment, make a separate directory, set the base paths in a fresh configuration, and regenerate all dependent artifacts. The retained raw sources and hashes identify the inputs needed to rebuild the data.

The stage order is:

1. Build and hash disjoint factual data and the separate generic-text probe.
2. Run `smoke.py teacher` and `capture.py teacher` on the official teacher.
3. Run `smoke.py student` and `capture.py student` on the official student.
4. Independently audit candidate facts; register aliases and exclusions; run `finalize_cohort.py`.
5. Run `oracle_stage.py --fit-maps` on CPU.
6. Run `oracle_stage.py --run`. The preserved v2 development round additionally ran `fit_memories.py --all`; its generic validation preservation check failed.
7. For the registered v3 refinement, build `data/generic_fit.jsonl` with `build_generic_fit.py`, capture `capture_generic_anchors.py`, then compile `fit_refinement.py`.
8. Run `evaluate.py --validation`; inspect the frozen selection. Factual, locality and generic-text preservation must all pass. If no candidate qualifies, the sealed test stays closed.
9. Run `run_final_window.py`, which sequentially executes the final test, complete text checkpoint export and fresh-process replay.
10. Build `export_full_model.py --build` on CPU and replay it with `--replay` inside a GPU service window if the full official-format artifact is required.
11. Run `audit_results.py`; inspect the semantic-review queue and verify original model hashes and service restoration.

On `.54`, GPU stages are invoked through `service_window.py`. It locks a shared lease, records the original state of the two explicitly allowed GPU services, temporarily stops them, enforces a child time limit, and restores their original state in `finally`. Each completed window's journal is archived before the next begins. Its service names and endpoints are specific to this machine.

Example bounded validation command on this machine:

```bash
env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /example/work/weight-space-programming-20261106/.venv-train/bin/python \
  service_window.py --seconds 1200 -- \
  /example/work/weight-space-programming-20261106/.venv-train/bin/python \
  evaluate.py --validation
```

The CPU numerical controls cover affine-map orientation and means, original-unit compensation, BF16 rounding, the actual MLP computation, hook cleanup, distinct-layer selection, bare-prompt evaluation and frozen selection behavior. The live smoke tests and exported-model replay are the stronger checks that the installed Qwen implementation behaves as expected.

## Package scope

The portable evidence package contains source code, registered data, manifests, source audits, compiled sparse patches, predictions and verification receipts. It does not duplicate the official multi-gigabyte models or all intermediate activation caches. Those remain in the experiment directory on `.54`. The manifest names and hashes omitted numerical inputs; reproducing the capture and compilation stages requires regenerating them or using the retained machine files.

Original model licensing is Apache 2.0. Dataset provenance and source licensing are retained in the dataset manifests. WikiText source text has its own attribution/share-alike requirements, recorded in `data/generic_manifest.json`.

## Primary sources

- [Plato's Key, Stanford Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- [Weight-Space Programming Writes In-Context Learning and Matches Fine-Tuning in Language Models](https://arxiv.org/html/2611.26841v2)
- [Official WSP study repository](https://github.com/y3nk0/weight-space-programming-study)
- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
- [Official Qwen3.5-4B model](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Official Qwen3.5-0.8B model](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [ROME and CounterFact](https://rome.baulab.info/)
- [Official WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)
