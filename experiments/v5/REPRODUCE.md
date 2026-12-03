# Reproducing and auditing V5

There are three separate operations: audit the saved evidence on CPU, evaluate the saved patch in a new GPU process, or retrain the patch. Only the CPU audit and workspace/data preparation were executed for this publication package. A fresh-process V5 GPU replay has **not** been certified.

All commands below assume a complete checkout of this repository and Python 3.10 or later. Keep the frozen `evidence/` directory unchanged. The supplied preparation tool refuses a nonempty destination and never runs a model or downloads files.

## 1. Verify bytes and rescore the recorded outputs

From the repository root:

```bash
python experiments/v5/check_integrity.py
python experiments/v5/analysis/audit_v5.py \
  --source experiments/v5/evidence \
  --out /tmp/v5-audit
```

`check_integrity.py` uses only the standard library, reads regular files, rejects symlinks and escaping paths in its manifests, and checks the complete public evidence file set plus the repository dependencies. For a standalone copy of the evidence package without its parent repository, `--evidence-only` skips the external V3/V4 dependency checks.

The audit requires NumPy. It evaluates the original normalization and secondary scoring functions over stored output strings, without importing the GPU runner as a module. It verifies 360 validation predictions and 420 final predictions, compares recomputed counts with the stored JSON, checks the selected candidate and preservation gates, measures exact prompt overlap, and validates all three NPZ patches without pickle loading. The derived tables and fixed-seed fact-cluster bootstrap can be inspected in the output directory. This proves consistency of the supplied records with their scorer; it does not rerun generation or recompute perplexity from model logits.

## 2. Prepare a new workspace

First inspect the copy plan without creating anything:

```bash
python experiments/v5/prepare_reproduction.py \
  --destination /tmp/v5-reproduction \
  --dry-run
```

Then prepare the workspace:

```bash
python experiments/v5/prepare_reproduction.py \
  --destination /tmp/v5-reproduction
```

The destination must be new or completely empty. Preparation verifies and copies the original V5 inputs and runner to the working root, the complete public evidence to `reference_v5/`, the imported V3 helpers to `source_v3/`, the inherited V3 data and patch from the repository root, the existing published V4 dependencies to `source_v4/`, and the follow-up development data to `source_followup/`. The `runs/` directory starts empty. A `PREPARATION_RECEIPT.json` records the sources and confirms that no GPU execution or downloads occurred.

The source paths are resolved from this script's repository location by default; `--repo-root` can specify another complete checkout whose dependency hashes match. The preparation script cannot use a modified dependency silently: it stops with the filename that failed verification.

### Rebuild the inputs on CPU

The frozen JSON inputs are sufficient to audit or run V5. Rebuilding them is an optional, separate check of the deterministic builder:

```bash
cd /tmp/v5-reproduction
python build_v5_data.py
python - <<'PY'
from pathlib import Path
import hashlib
names = ('training.json', 'validation.json', 'sealed_test.json', 'protocol.json')
for name in names:
    actual = Path(name).read_bytes()
    original = (Path('reference_v5') / name).read_bytes()
    assert actual == original, name
    print(name, hashlib.sha256(actual).hexdigest())
PY
```

The builder overwrites the **working copies** of those four files. The snapshots under `reference_v5/` remain unchanged. Its inputs include previous V3/V4 and follow-up prompts and base-model continuations; those are included or resolved by `DEPENDENCIES.json`. Building data performs no inference. Historical V3/V4 code is preserved for context; this package does not claim to retrain every earlier experiment.

## 3. Supply the original model directories

The original runner uses `Qwen3_5ForCausalLM` with local-only model/tokenizer loading, BF16 weights, eager attention, one visible NVIDIA RTX 3090, greedy generation, thinking disabled, and a 32-token limit. Its imported configurations can include vision fields; the instantiated class uses the text model.

| Role | Source model | Recorded revision |
|---|---|---|
| Student | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `2fc06364715b967f1860aea9cf38778875588b17` |
| Comparison teacher | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

Supply already available original model directories in a **new** preparation invocation, for example:

```bash
python experiments/v5/prepare_reproduction.py \
  --destination /tmp/v5-gpu-reproduction \
  --student-model /path/to/original/student08b \
  --teacher-model /path/to/original/teacher4b
```

The script verifies every imported shard against [the original import receipt](evidence/runs/import_receipt.json), verifies the student's configuration against its frozen copy, and requires the model configuration and tokenizer files. It then creates links named `models/student08b` and `models/teacher4b` to the supplied directories; it does not modify their files. A differently packaged model can have equivalent tensors but different shard hashes, so it will fail this exact-byte preparation check. No automatic download or conversion is attempted.

The receipt preserves these original shard hashes:

| Role and shard | SHA-256 |
|---|---|
| Student, `model.safetensors-00001-of-00001.safetensors` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| Teacher, `model.safetensors-00001-of-00002.safetensors` | `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` |
| Teacher, `model.safetensors-00002-of-00002.safetensors` | `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` |

The historical receipt does not contain tokenizer hashes or a complete dependency lock. The original V5 record names **PyTorch 2.13.0+cu130** and **Transformers 5.5.3**; these are preserved observations, not a newly tested installation recipe. The root repository's requirements describe an earlier setup and are not an exact V5 environment lock. A compatible Python/NumPy/safetensors/accelerate stack and GPU driver must also be supplied. Preparation validates files, not CUDA availability or package compatibility. See [run_info.json](evidence/runs/run_info.json) and [the imported student config](evidence/models/student08b/config.json).

## 4. Opt-in evaluation of the saved patch

This step is new GPU execution. It is supplied as a reproduction utility and was not run during the publication audit. From a workspace prepared with the models and a compatible environment:

```bash
cd /tmp/v5-gpu-reproduction
CUDA_VISIBLE_DEVICES=0 python replay_v5.py --include-teacher
```

The utility requires exactly one visible RTX 3090, verifies the saved input/patch/base-layer hashes, loads the original student, evaluates the base, V3, V4 and selected V5 patches on the original final cases and language probe, and restores the original last-layer weights in memory. `--include-teacher` also evaluates the 4B comparison model. Without that option only student-based arms are replayed.

It writes `runs/replay_results.json` and `runs/replay_receipt.json`. The receipt compares raw output strings, primary/secondary scoring flags and counts with the frozen run, and reports the perplexity difference. It exits with status 2 if recorded outputs or counts differ. It refuses to overwrite a previous replay. Inspect the new receipt and environment before claiming successful reproduction. Merely having this utility, its syntax passing, or the original run's in-memory restoration check is not evidence that a new process reproduces V5.

The selected saved artifact is `reference_v5/runs/v5_step350.npz`, SHA-256 `d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960`. The other two candidates remain available for inspection. This replay does not regenerate training states or retrain the patch.

## 5. Opt-in full V5 retraining

Prepare another new workspace, with both model directories supplied. Then run the unchanged original runner there:

```bash
cd /tmp/v5-new-training-run
CUDA_VISIBLE_DEVICES=0 python run_v5.py
```

The runner captures student activations, fits the sparse patch for 350 steps with snapshots at steps 100/200/350, evaluates validation candidates, freezes selection, opens the final V5 cases, evaluates the selected patch and comparison arms, and writes new results into its working `runs/` directory. It creates a local activation cache and sparse candidate files. It does not export a full modified checkpoint. Allow sufficient disk space, GPU memory and runtime; no new timing or memory benchmark is claimed here.

Use a new workspace for each attempt because the original runner writes its output filenames directly. Preserve the preparation receipt, complete logs, package versions, device model and new hashes. Compare outputs, selected candidate, gates, patch values and language-probe scores with the frozen evidence. Training kernels and unrecorded environment details can affect exact bytes or outputs. A new run is an additional experiment, and differences should be reported rather than replacing the historic evidence.

## What remains unverified

The public data-builder replay and CPU audit can be checked without model access. Fresh-process saved-patch inference, full retraining, model/tokenizer behavioral equivalence, GPU memory/runtime, multi-seed stability and broad benchmark performance remain outside this publication verification. The release does not include full checkpoints or the original activation cache. Third-party data and model terms remain applicable; see [the attribution notes](analysis/THIRD_PARTY_NOTES.md).
