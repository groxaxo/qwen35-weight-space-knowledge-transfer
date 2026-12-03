# Evidence provenance and transformations

The evidence package was assembled on 4 December 2026 from the retrieved V5 experiment directory. `evidence/ORIGINAL_SOURCE_HASHES.json` records the original retrieval checksums. `evidence/MANIFEST.json` records both the original checksum and the checksum of the actual public bytes for each packaged file. Its own integrity is anchored by the Git commit that contains this release; hashes detect byte changes but do not independently establish authorship, experiment timing, or scientific validity.

## Original and public bytes

Every one of the 38 evidence files has an original SHA-256, public SHA-256, original byte length, public byte length, and an explicit transformation list. Thirty files are byte-identical. Eight have only the transformations below:

| Transformation | Files | Meaning |
|---|---|---|
| Machine-home prefix | `source_v3/experiment.json`, `source_v3/runs/selection.json`, `source_v3/runs/training_selection.json`, `source_v4/capture_new.py`, `source_v4/compile_v4.py`, `source_v4/make_data.py` | The original machine-specific home prefix is replaced with `/example/work/`; suffixes, code logic, and historical metadata are preserved. |
| Physical GPU UUID | `runs/run_info.json`, `runs/FINAL_REPORT.json` | The physical-device identifier is replaced with `GPU-REDACTED`. The GPU model, software versions, scores, and run receipts are unchanged. |

The manifest records the exact replacement counts. No factual labels, prompts, raw answers, score flags, numerical results, selected candidate, model revisions, or NPZ contents were edited. A credential-pattern inspection found no credential requiring removal. Redacted legacy paths are provenance placeholders and are not intended to point at a reader's filesystem.

Historical SHA-256 references **inside** original metadata still refer to the original bytes. For a redacted file, readers must use the manifest's `public_sha256` to verify the public file, and `original_sha256` to compare with the historic receipt. These are separate checks. The selected V5 patch, all three candidate NPZs, the V5 runner and builder, frozen inputs, prediction files, and selection receipt remain byte-identical to the originals.

## Scope and dependencies

The package contains sparse patch arrays, not full model weights. The original activation cache is excluded; its historical hash remains in `runs/capture_receipt.json`. The student model's small configuration file is included for architecture provenance. Exact source-model revisions and original imported shard hashes are retained in `source_v3/experiment.json` and `runs/import_receipt.json`; tokenizer file hashes and a complete original environment lock were not recorded.

`DEPENDENCIES.json` lists 21 existing repository files needed for a prepared workspace: V3 data and provenance, the selected V3 patch, and V4 inputs, predictions, published portable source and selected patch. The V3 numerical data are checked against the imported V3 selection contract. The V4 JSON inputs/results match the imported V5 copies exactly. Three published V4 source files differ from the historical copies because the existing repository made their paths portable; both forms are kept distinct. The preparation script takes working V4 files from the existing repository and retains the historical versions under `reference_v5/source_v4/`.

The inherited `source_v3/experiment.json` is a historical V3 specification. Its `no_gradients: true` declaration and multi-layer search settings are not the V5 training protocol. V5's own `protocol.json` and `run_v5.py` explicitly specify gradient-based, last-layer sparse refinement.

## Derived analysis

`analysis/audit_v5.py` reads the public evidence and generates `analysis/derived/`. Its output hashes refer to those public input bytes. All 780 stored prediction rows are rescored; all counts, checkpoint-selection logic and reported gates are checked. NPZ checking uses `allow_pickle=False`. The retrospective bootstrap and manual scoring review are marked as analysis added after the original run, and do not alter primary scores.

The methods, statistical, fact-source and third-party notes are derived explanatory documents rather than original run receipts. Raw-text attribution is restored with a separate sidecar so that `training.json` itself remains unchanged. See [README.md](README.md) for source and license links and [REPRODUCE.md](REPRODUCE.md) for the distinction between CPU verification and new GPU work.
