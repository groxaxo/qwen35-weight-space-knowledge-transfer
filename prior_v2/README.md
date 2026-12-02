# Qwen3.5 4B → 0.8B: revised factual weight editing

This is a reproducible research experiment on a local `.54` machine. It evaluates whether selected, independently checked facts that the 4B model recalls can be made easier for the 0.8B model to recall through edits to existing MLP weights. See `RESULTS.md` for the measured verdict and `METHOD_REVISED.md` for the algorithm and its limits.

The final model, when exported, answers ordinary prompts. Inference does not load the teacher, fact dataset, activation maps, memory NPZ files, retrieval index, or intervention hooks. This is a bounded factual-recall experiment; it does not establish broad compression of the teacher's knowledge or reasoning.

## Machine and model identities

Experiment directory:

```text
/example/work/qwen35-transfer-revised-20261203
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

The original model files remain in `/example/work/qwen35-plato-wsp-hybrid-20261202/models/`. The previous experiment is preserved separately.

## Use the complete text checkpoint

After checking the measured status in `runs/promotion.json`, ordinary text inference is:

```bash
cd /example/work/qwen35-transfer-revised-20261203
/example/work/weight-space-programming-20261106/.venv-train/bin/python infer.py \
  --model /example/work/qwen35-transfer-revised-20261203/exports/qwen35_08b_revised_transfer \
  --prompt "Where did Reynaldo Hahn die?"
```

`infer.py` only loads the tokenizer and complete checkpoint through Transformers. Its default generation budget is 128 tokens; the registered evaluation uses greedy decoding with 32 new tokens and thinking disabled. Changes to prompting, thinking, sampling, precision or serving software require their own checks.

The experiment does not replace any production service. The exported model is a separate artifact. If a full official-format checkpoint is also delivered, its separate export/replay receipts describe exactly what was preserved and tested; unchanged vision tensors do not establish unchanged image-task accuracy.

## Inspect the evidence

| File | Meaning |
|---|---|
| `experiment.json` | Fixed layers, doses, rank, compiler grid and model revisions |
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
6. Run `oracle_stage.py --run`, then `fit_memories.py --all`.
7. Run `evaluate.py --validation`; inspect the frozen selection. If it is ineligible, the sealed test stays closed.
8. Run `run_final_window.py`, which sequentially executes the final test, complete checkpoint export and fresh-process replay.
9. Independently audit the recorded predictions and verify the original model hashes and service restoration.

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
