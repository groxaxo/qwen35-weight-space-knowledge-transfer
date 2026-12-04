# Reproducing the frozen 32k feedback experiment

This package preserves the measured sources, protocol, data and receipts byte for byte. A new trial must use a separate workspace. Its generation allowance is **32,768 new tokens per candidate**, up to **98,304 per three-candidate policy**; prompts remain limited to 4,096 tokens. Normal EOS termination is retained. The original and V5 student states and the teacher reference run sequentially on one visible RTX 3090.

There are two useful operations: audit the saved evidence without a GPU, or stage the unchanged inputs and execute a new experiment with the original model files. Staging does not itself establish a successful GPU reproduction.

## 1. Audit the saved evidence on CPU

Set `FR_SOURCE` to the directory containing this file, `protocol.json` and `runs/`. For an unmodified publication package, use its experiment directory rather than the repository root.

```bash
FR_SOURCE=/absolute/path/to/feedback-resynthesis-32k-package
python -B "$FR_SOURCE/audit_results.py"
```

This audit uses the standard library and the included controller. It verifies the completed report, source/data hashes, prompt provenance, selected candidates, receipts, public-only selection and paired outcome counts. It neither loads a model nor runs candidate code. It writes the derived `runs/integrity_audit.json` and requires the completed `runs/FINAL_REPORT.json`; a still-running experiment has no final audit yet.

The separate `compare_budgets.py` utility compares completed saved 512-token and 32k evidence without a GPU. Point it explicitly at the published experiment directories:

```bash
FR_REPO=/absolute/path/to/qwen35-weight-space-knowledge-transfer

python -B "$FR_SOURCE/compare_budgets.py" \
  --baseline "$FR_REPO/experiments/v5-feedback-resynthesis-pilot-20261204" \
  --candidate "$FR_SOURCE" \
  --check-only
```

Use `--check-only` for public-package validation: the published derived reports preserve their original host paths, and the command validates evidence without replacing those reports. To produce a fresh derived report for your checkout, choose a new separate output directory:

```bash
python -B "$FR_SOURCE/compare_budgets.py" \
  --baseline "$FR_REPO/experiments/v5-feedback-resynthesis-pilot-20261204" \
  --candidate "$FR_SOURCE" \
  --output-dir /absolute/path/to/new-budget-comparison
```

These offline checks verify consistency of saved records. They do not replay inference, independently execute generated programs, or prove general correctness beyond the recorded tests.

## 2. Reuse the existing V5 preparation helper

`pilot_common.py` imports a sibling directory with the exact name **`qwen35-transfer-v5-3090-20261203`**. Preserve that layout instead of editing its source. The repository already supplies `experiments/v5/prepare_reproduction.py`, which validates the published V5 dependencies and copies its runner and helpers. Use that helper with existing local student and teacher model directories.

Choose a new workspace parent and a complete repository checkout:

```bash
FR_REPO=/absolute/path/to/qwen35-weight-space-knowledge-transfer
FR_WORK=/absolute/path/to/new-feedback-reproduction
FR_V5="$FR_WORK/qwen35-transfer-v5-3090-20261203"
FR_STUDENT=/absolute/path/to/original/student08b
FR_TEACHER=/absolute/path/to/original/teacher4b

python -B "$FR_REPO/experiments/v5/prepare_reproduction.py" \
  --repo-root "$FR_REPO" \
  --destination "$FR_V5" \
  --student-model "$FR_STUDENT" \
  --teacher-model "$FR_TEACHER" \
  --dry-run

python -B "$FR_REPO/experiments/v5/prepare_reproduction.py" \
  --repo-root "$FR_REPO" \
  --destination "$FR_V5" \
  --student-model "$FR_STUDENT" \
  --teacher-model "$FR_TEACHER"
```

The helper requires a new or completely empty destination. It downloads nothing, does not run models, and creates model links after verifying the recorded shard hashes. It copies historical V5 evidence into `reference_v5/` while leaving working `runs/` empty.

The feedback experiment expects the selected existing V5 patch and import receipt in that working `runs/` directory. Copy just these two frozen artifacts with exclusive creation:

```bash
python -B - "$FR_V5" <<'PY'
from pathlib import Path
import hashlib, shutil, sys
root = Path(sys.argv[1])
for name in ("v5_step350.npz", "import_receipt.json"):
    source = root / "reference_v5" / "runs" / name
    target = root / "runs" / name
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()
    print(name, hashlib.sha256(target.read_bytes()).hexdigest())
PY
```

The selected patch SHA-256 is `d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960`. This step reuses that saved patch; it does not train V5. If either destination file already exists, inspect that workspace rather than overwrite it.

## 3. Stage the frozen feedback inputs

The included `stage_fresh_run.py` is a small, standard-library preparation utility. It requires the prepared V5 sibling and existing matching model inputs. It verifies the measured source/data hashes, the recorded protocol/runner hashes, the reused preflight receipts, the imported V5 helper hashes, the selected V5 patch and model shard hashes before any copy.

```bash
FR_TRIAL="$FR_WORK/qwen35-feedback-resynthesis-32k-new-trial"

python -B "$FR_SOURCE/stage_fresh_run.py" \
  --source "$FR_SOURCE" \
  --destination "$FR_TRIAL" \
  --dry-run

python -B "$FR_SOURCE/stage_fresh_run.py" \
  --source "$FR_SOURCE" \
  --destination "$FR_TRIAL"
```

The trial must be new or entirely empty and separate from the source package. Preparation copies unchanged measured code, the frozen protocol and data, and only `runs/preflight.json` and `runs/fixture_probe.json` into the trial's initial `runs/` directory. It writes `STAGING_RECEIPT.json` with copied hashes. It copies no model outputs, public selections, final results or previous run metadata. It changes no V5 files, downloads nothing, and executes neither GPU work nor candidate programs.

**Do not run `prepare.py` or `build_contracts.py` over this frozen trial.** Their historical source is retained for provenance; rerunning preparation would regenerate artifacts and does not preserve the precise parent/protocol record used by this 32k comparison. The copied frozen inputs and receipts are the measured experiment's starting point.

Likewise, `fixture_probe.py` contains a historical sibling dependency named `qwen35-transfer-v11-r2-feedback-20261204`. It was used to regrade already exposed V11-r2 engineering fixtures. The copied `runs/fixture_probe.json` is sufficient frozen fixture evidence for this experiment and its offline audit. Re-executing that historical script requires the original V11-r2 fixture files and is a separate operation.

The historical absolute `parent_directory` fields are provenance only; the runner does not use them to locate the parent experiment. Keep their bytes unchanged.

## 4. Required models, environment and sandbox

Use the original imported model packaging. The recorded revisions are:

| Role | Official model | Revision |
|---|---|---|
| Student | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `2fc06364715b967f1860aea9cf38778875588b17` |
| Teacher | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

The existing V5 preparation helper validates all weight shards against its published `runs/import_receipt.json` and checks the student configuration. The new staging helper cross-checks the receipt against the feedback run's measured `runs/run_info.json` and hashes every supplied shard again. Matching tensors repacked into different shard bytes will fail this exact-byte check. The original records do not provide tokenizer hashes or a complete dependency lock, so matching weight hashes alone does not certify the entire runtime.

Reuse a compatible existing Python environment. The measured host used `/home/op/miniforge3/envs/ai-toolkit/bin/python`. Its [environment receipt](runs/environment_receipt.json) records:

| Component | Recorded version |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.13.0+cu130 |
| Transformers | 5.5.3 |
| NumPy | 1.26.4 |
| safetensors | 0.9.0rc1 |
| accelerate | 1.16.0 |
| tokenizers | 0.22.2 |
| NVIDIA driver | 595.58.03 |

These are recorded observations, not a newly validated installation recipe or a complete transitive dependency lock. The `fla` module was present and `causal_conv1d` was absent; the measured run used the observed PyTorch fallback. Preserve this execution environment for a close reproduction and report any kernel-path change. The environment receipt also pins the imported V5 runner and common/keyed-memory/scoring helpers, which the staging utility verifies. See the repository's `experiments/v5/REPRODUCE.md` for the underlying V5 setup and limitations.

The inherited model loader uses `Qwen3_5ForCausalLM`, local-only model/tokenizer files, BF16 and **eager attention**. The chat template disables thinking. Retain these settings for this reproduction; a different attention backend or inference server is an additional experimental change.

The candidate sandbox requires a working local Docker daemon and the already available pinned image:

```text
python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
```

Candidate execution uses the included `sandbox.py`: network disabled, read-only filesystem, unprivileged execution, 512 MiB memory, one CPU, 64 PIDs and a 20-second timeout. Keep these limits unchanged. The preparation utilities neither pull the image nor check Docker/CUDA compatibility. Confirm that the required image and a free RTX 3090 are available before starting a new run.

## 5. Execute the staged trial on one GPU

This step performs a **new experiment**. First identify a free RTX 3090 and bind exactly that GPU; the runner rejects multiple visible devices. Its original/V5 student work and teacher work share that single visible device sequentially.

```bash
FR_PYTHON=/absolute/path/to/existing/environment/bin/python
FR_GPU=GPU-uuid-of-the-free-3090

cd "$FR_TRIAL"
CUDA_VISIBLE_DEVICES="$FR_GPU" \
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$FR_PYTHON" -B -u run_pilot.py > execution.log 2>&1
"$FR_PYTHON" -B audit_results.py
```

On the measured host the existing environment is `/home/op/miniforge3/envs/ai-toolkit/bin/python`. The device UUID in a historical receipt identifies the measured GPU; select a currently free device rather than assuming it is still free.

The runner preserves the greedy batch size of four and singleton sampled decoding, writes each physical generation to a unique file before grading, freezes all public selections before withheld scoring, and writes `runs/FINAL_REPORT.json` only after completion. Original checkpoint hashes are checked before and after the experiment. The V5 patch is applied in memory, then the original last-layer values are restored; no full modified checkpoint is exported.

Use a new staged destination for another trial. Existing retained generations or a final report trigger overwrite protection. A partial run needs an explicit recovery procedure based on its saved generation records; rerunning the command in place is not an automatic resume mechanism.

## What a reproduction can establish

Preserve the staging receipt, new run metadata, logs, raw generations and final audit. Compare full-contract outcomes, paired task differences, stopping reasons, token use, parse/resource failures, runtime and memory with the frozen results. Report deviations instead of changing the reference evidence.

The 32k allowance is a maximum, not a requirement to emit 32k tokens. EOS may still end a candidate much earlier. Greedy/sampled numerical behavior can vary with the runtime, and a larger allowance does not guarantee improved answers.

These are the same 20 hand-authored development families used in the 512-token pilot. A fresh process or a longer budget does not make them an independent confirmation set, a broad coding benchmark, or evidence of a new weight-transfer method. CPU staging/auditing alone is not a certified GPU replay.
