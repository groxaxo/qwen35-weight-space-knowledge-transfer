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
