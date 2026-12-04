# Public release — scope, integrity, and reproduction

Published 2026-12-03 from the locally retained experiment and its 147-file evidence bundle.

## What is included
All inspectable analysis, code, test scripts, selected data, source manifests, compact NPZ weight patches, historical v2 failure evidence, final answer predictions, validation outcomes, checkpoint tensor inventories, and fresh-process replay receipts from the portable evidence bundle.

## What is deliberately omitted
- Two full exported model checkpoints (approximately 3.1 GB combined), original teacher/student weights, and generated activation caches. These remain on the experiment host and are not required to inspect the published findings.
- Any machine credentials or tokens. None were found in the evidence bundle during the public scan.

## Public-copy redactions
The portable evidence originally included machine-specific internal-service names and a private health-check IP address. These are replaced with example service names and localhost URLs in this public copy. The original local workspace prefix and prior-experiment scratch prefix were also replaced with non-identifying example paths. A nonpublic human nickname was removed from prose.

**Implication:** EVIDENCE_MANIFEST.json and some embedded SHA256 fields in experiment receipts describe the original local pre-redaction bundle; they are not a valid integrity checksum of the redacted public copies. PUBLIC_SHA256SUMS.txt records the actual published file bytes. Frozen numerical test results, values, answer strings, evaluation logic, and model tensor hashes were not changed by these privacy redactions.

## Reproducing
1. Download both official Qwen models at the immutable revisions documented in README.md. Set teacher_path and student_path in experiment.json to those local directories.
2. Install dependencies from requirements.txt into a compatible PyTorch environment (CUDA build must match GPU and host). The tested environment used one 12 GB GPU and sequential teacher/student inference.
3. Review README.md and METHOD_REVISED.md for registered stage order and frozen protocols.
4. If using service_window.py on a shared GPU, set QWEN_WSP_SERVICE_A and QWEN_WSP_SERVICE_B to two explicitly authorized systemd user units, and QWEN_WSP_HEALTH_A/QWEN_WSP_HEALTH_B to their actual health URLs. The examples deliberately do not target real services. No unattended service mutation is required for standalone analysis.
5. Do not treat re-execution after changing file paths, software, random selection, or data as an exact original frozen run; record any differences as a new run.

## Interpretation
The student improved on 18 preselected factual associations, evaluated through 54 withheld wordings. The Plato-style hidden-state swaps did not yield an eligible teacher-derived memory. Causal student-space edits were successful; broader teacher knowledge transfer remains unproven. Three unrelated-answer regressions and small generic perplexity degradation are fully reported.


## December 3 v4 negative result

The experiments/v4-multiform-20261203/ directory records the multiform revision, five compiled candidates and an independent 92-question final test. Only v3 remains approved for its limited factual scope. Text/JSON files in the v4 folder have had machine-specific workspace prefixes redacted; numerical outcomes and binary weight patches are unchanged.

## December 4: complete V5 paper and audited evidence

The V5 publication expands the earlier aggregate-only release. The new experiments/v5/evidence directory contains the original V5 runner, builder, inputs, predictions, optimization/capture/selection receipts, imported helper snapshots, student configuration and all three compact NPZ patches. The original V5 protocol and aggregate_results files remain unchanged.

The V5 evidence manifest records both original and public SHA-256 values for 38 files: 30 are byte-identical; eight have only declared machine-path or GPU-identifier redactions. Prediction values, labels, numerical results and sparse patch bytes remain unchanged. The new full-repository PUBLIC_SHA256SUMS.txt describes the current public files; it supersedes the older public checksum inventory.

A CPU audit reproduces all 780 saved scores and independently rebuilds the aggregate counts, selection and gate decisions using the isolated original scorers. The original data builder reconstructs training, validation, final questions and protocol byte-for-byte in a new workspace. No new model inference or training was performed. The recorded V5 environment differs from older root requirements; see the V5 reproduction guide.

The paper and arXiv source package are under papers/v5. The author confirmed the name Facundo Vladimir Jagodnik and affiliation Independent Researcher, Auckland, New Zealand. Significant AI assistance is disclosed. Preparation or GitHub publication does not imply an arXiv submission, arXiv identifier or peer review; current status is documented separately.

Third-party attribution remains distinct from the repository's Apache license. The V5 analysis directory provides a 64-row WikiText article/source sidecar and preserves the upstream license-version discrepancy. It does not assign an invented blanket license to CounterFact or imported source prose.

## December 4 coding-neuron MRI studies

The [coding-neuron MRI report](experiments/coding-neuron-mri-20261204/README.md) covers a positive constrained repair study and two free-form Python tests. Its evidence includes boolean verdicts, numeric selected and matched channel indices, summary receipts, and a CPU check of the published scores and intervals. The coding release leaves earlier experiment artifacts intact. The public checksum inventory covers all new report files.


## December 5 Qwen4 to Qwen3.5-9B adapter study

The [9B report](experiments/qwen35-9b-adapter-study/README.md) publishes the freeze manifests, fit receipts, exact benchmark inputs, paired verdicts, model and grader code, and CPU verification. The [Hugging Face release](https://huggingface.co/groxaxo/Qwen3.5-9B-Answer-Only-Coding-Adapter) carries the selected checkpoint and experimental control weights.


## December 5 V20 reasoning adapter

The [V20 report](experiments/qwen35-9b-v20/README.md) includes the deterministic curriculum generator, frozen data and supervision, original response records, training receipts, and a CPU audit. Its portable trainer and evaluation reuse the earlier 9B adapter hooks and the V5 preservation evidence. The [Hugging Face release](https://huggingface.co/groxaxo/Qwen3.5-9B-V20-Reasoning-Adapter) includes the exact V20 and answer-only control tensors.
