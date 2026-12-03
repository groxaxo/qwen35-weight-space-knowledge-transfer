# Publication notes: V11-r2

## Source and portability

The completed source run is retained on host 12700 at `/home/op/Projects/qwen35-transfer-v11-r2-feedback-20261204`. The publication branch starts from V6 commit `d379588148a52250edca647a243c85cf0ebcb8a1` and reuses its bundled V5 patch, helper source, preservation data, model import receipt and anchors.

Two publication-only source edits change paths:

| File | Publication change |
|---|---|
| `pilot_common.py` | Default V5 reference resolves to the sibling V6 `v5_reference`; `CCNT_V5_REFERENCE` can override it. |
| `parent_run_v11.py` | Anchor path resolves to the sibling V6 `anchors.json`; `CCNT_ANCHORS` can override it. |

The runner, scoring logic, protocol and input JSON are otherwise copied exactly. `SOURCE_PROVENANCE.json` records original and published source hashes. `runs/run_info.json` records hashes of the source run, which legitimately differ for those two relocated modules. Do not treat the publication copies as byte-identical execution source.

`parent_receipt.json` describes the V11 files copied **before** V11-r2 corrections. It is historical provenance, not a checksum manifest for the corrected current files. `ORIGINAL_RUN_README.md` preserves the source-run README, including its original host paths.

## Partial attempt

The first V11-r2 attempt, queue job `f1cc8024d6e1`, was stopped after the independent static task audit found the incompatible I/O tasks, order-sensitive subset scorer, and standard-library `json` rejection. Its partial scores do not enter the completed comparison. The source archive retains its complete snapshot in `attempts/attempt1-task-policy-mismatch`.

The public package includes the stop reason and attempt metadata. Any omitted partial prediction files are explicitly named and hashed in the omission manifest. All final comparison arms are rerun using the corrected protocol.

## Scoring interruption and exact resumption

The corrected job `2bf450729a66` completed four baseline generations, then stopped because the infrastructure guard rejected a generic sandbox error from an infinite generated iterator. The 512 MB memory limit was independently reproduced and confirmed using Docker's `OOMKilled` state. The corrected sandbox retains containers long enough to inspect that state, then cleans them up in `finally`. Confirmed OOM and timeouts are model failures; unknown infrastructure failures remain a hard stop.

Job `e68f17623a38` resumes the same fixed protocol. All four original baseline JSON files are included under `attempts/attempt2-resource-classification/runs/`, including their old resource classification. They are provenance, not the final score receipts. The final `runs/` files contain the same raw generated code regraded with corrected telemetry. `runs/baseline_recovery.json` and `RECOVERY_PROVENANCE.json` record the file and raw-output hashes. `runs/resource_limit_regrade_verified.json` contains the CPU-only OOM and cleanup verification. No generation was selected, discarded or rerolled during recovery.

`verify_public_evidence.py` checks original source-file hashes, exact prompt/ID/raw-output equality for all four recovered arms, the saved OOM sample, and final score/gate consistency. A fresh reproduction with empty `runs/` generates the baselines; running with the published matching caches intentionally resumes them after the same guards.

## Included and omitted numerical artifacts

Exact final prompts, generated code, JSON receipts, calibration records, selected direction vectors and gate decisions are included. Large raw teacher/student activation captures are reproducible intermediates and may be omitted from Git; exact paths, sizes and hashes are recorded in `OMITTED_ARTIFACTS.json`. The full host archive retains them.

No source model shards, exported models, credentials or environment files are included. The original V11 sealed-task file is neither copied into this experiment nor read by its runner. The sibling V6 sealed data already present on this branch belongs to that earlier published experiment.

## Interpretation

The primary evidence is `runs/FINAL_REPORT.json`. Legacy parent results and abandoned partial outputs must not be mixed with it. This is a reused-development diagnostic, with the dataset ambiguities and task exclusions stated in `protocol.json`. It does not establish broad coding transfer, an official benchmark score or independent final-test generalization.
