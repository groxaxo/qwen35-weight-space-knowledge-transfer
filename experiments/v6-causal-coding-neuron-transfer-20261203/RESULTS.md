# V6 — Causal Coding Neuron Transfer: measured one-3090 pilot

**Decision:** Reject globally enabled coding patch; preserve V5.
**Teacher-specific neuron advantage demonstrated:** False.

## Execution and data
- 12700, one physical RTX 3090 GPU 0 per sequential job; existing ai-toolkit environment. Teacher job e30813279ded; student job 0ccaaed141ac.
- Teacher and student BF16, frozen source files; pre-existing V5 patch protected. No new environments or model downloads.
- Training candidates 200; teacher verified 156; V5-failed teacher-success cohort 74; training examples 74.
- Disjoint source group/function name/lexical filter; 16 causal development tasks, 24 model-selection tasks, 40 sealed code tasks. Additional 66 fresh-wording preservation prompts.
- Code is graded with all 10 source tests in network-isolated, resource-limited Python containers. This is a function-level Python benchmark, not SWE-bench Pro.

## Teacher localization (all 256 donor units together)
| Arm | Code pass@1 | Sampled solution CE | Copy CE |
|---|---:|---:|---:|
| baseline | 15/16 | 0.6521 | 0.6691 |
| selected | 14/16 | 0.6608 | 0.6511 |
| control | 16/16 | 0.6502 | 0.6798 |
Rescue outputs exact: 8/8. All registered causal gates: True. One task regression is weak evidence, not a statistically established coding module. The 128-unit subset was not independently ablated.

## Alignment and stable sparse writing
| Teacher→student blocks | Input cosine | Output cosine | Selected-neuron activation cosine (256 budget) | Contrast target relative error | Max abs down weight |
|---|---:|---:|---:|---:|---:|
| 11→7 | 0.7987 | 0.6076 | 0.6996 | 1.5696 | 0.0186 |
| 19→15 | 0.8179 | 0.7223 | 0.7842 | 1.1142 | 0.0097 |
| 27→19 | 0.7976 | 0.7751 | 0.6947 | 1.9223 | 0.0110 |
| 31→23 | 0.8349 | 0.9246 | 0.8144 | 1.4890 | 0.0192 |
Maps were fit on 3984 paired rows, with 1008 held-out calibration rows. Input/output geometry is imperfect; teacher-specific contrast replication error >1 is evidence of poor fidelity, not successful direct state transfer. Stable constrained down weights avoid the previous 1000-fact numerical blowup.

## Development (prior to sealed access)
| Arm | Coding | Reused V5 preservation | Generic PPL | Sampled teacher-solution CE |
|---|---:|---:|---:|---:|
| original | 11/24 | 20/60 | 18.4004 | — |
| v5 | 13/24 | 54/60 | 18.7068 | 0.8958 |
| direct128 | 12/24 | 53/60 | 18.7878 | 0.8948 |
| direct256 | 11/24 | 54/60 | 18.8485 | 0.8915 |
| projected_refined | 13/24 | 52/60 | 18.8406 | 0.2579 |
| shuffled_refined | 13/24 | 52/60 | 18.8336 | 0.2265 |
| native_refined | 11/24 | 52/60 | 18.7324 | 0.2087 |
Direct initialization selection: direct128 (128 units). Diagnostic candidate frozen before sealed access: shuffled_refined. Development-qualified candidates: False. The projection gate permits lower teacher-forced CE even without greater executable pass rate; this is not proof of coding improvement.

## Sealed results — no model tuning after access
| Arm | Code pass@1 | Known V5 facts | Other V5 controls | PPL | Fresh V5 wordings | Fresh locality |
|---|---:|---:|---:|---:|---:|---:|
| original | 19/40 (47.5%) | 8/54 | 14/30 | 16.8048 | 1/18 | 8/48 |
| v5 | 19/40 (47.5%) | 53/54 | 15/30 | 17.0519 | 18/18 | 11/48 |
| projected_refined | 14/40 (35.0%) | 53/54 | 13/30 | 17.1652 | 18/18 | 9/48 |
| shuffled_refined | 14/40 (35.0%) | 51/54 | 15/30 | 17.1398 | 17/18 | 8/48 |
| native_refined | 15/40 (37.5%) | 52/54 | 17/30 | 17.0711 | 18/18 | 10/48 |
| direct128 | 16/40 (40.0%) | 53/54 | 15/30 | 17.0920 | 18/18 | 9/48 |
| teacher | 27/40 (67.5%) | 42/54 | 28/30 | 8.9955 | 15/18 | 20/48 |

### Paired comparisons relative to V5
| Arm | Recovered | Regressed | Delta pp | 95% bootstrap CI pp | Exact paired p | Teacher-success/V5-failure recovered |
|---|---:|---:|---:|---|---:|---:|
| projected_refined | 3 | 8 | -12.5 | [-27.5, 2.5] | 0.2266 | 3/9 |
| shuffled_refined | 4 | 9 | -12.5 | [-30.0, 5.0] | 0.2668 | 4/9 |
| native_refined | 3 | 7 | -10.0 | [-25.0, 5.0] | 0.3438 | 3/9 |
| direct128 | 0 | 3 | -7.5 | [-17.5, 0.0] | 0.2500 | 0/9 |

Projected+refined vs native sparse SFT: -2.5 pp, CI [-15.0, 10.0]. Projected+refined vs shuffled: 0.0 pp, CI [-10.0, 10.0]. Neither a likelihood reduction nor an unreplicated score difference alone establishes neuron transfer.

## Patch integrity
| Patch | Units | Changed entries relative to V5 | Max absolute down weight |
|---|---:|---:|---:|
| direct128 | 128 | 392945 | 0.010376 |
| direct256 | 256 | 785928 | 0.019165 |
| shuffle128 | 128 | 392955 | 0.010193 |
| shuffle256 | 256 | 785909 | 0.020996 |
| native128 | 128 | 0 | 0.066406 |
| native256 | 256 | 0 | 0.068848 |
| projected_refined | 128 | 392917 | 0.017700 |
| native_refined | 128 | 391137 | 0.070312 |
| shuffled_refined | 128 | 392895 | 0.018066 |

Protected V5 units: 54; original teacher and student files, V5 patch, all frozen data and selected patch hashes verified. No model was overwritten. All scored patches are actual BF16 weight assignments with no active teacher, training hook or retrieval oracle.

## Limitations and next revision
- Function-level Python tasks are a narrow capability probe, not real repository repair. A 40-task sealed sample has wide uncertainty. Group/signature/lexical filtering does not establish semantic or pretrained-model decontamination.
- Code-only pass@1 with fixed 256-token cap, fixed 8-example batch policy and AST restrictions; may penalize valid solutions outside the allowlist. No official SWE-bench Pro score.
- Ranking by code-vs-copy activation contrast, not proof that individual neurons implement a transferable algorithm. Causal probe assesses the whole donor group. Input/output maps were fitted on ordinary MLP outputs, not proven to align each neuron contribution.
- Selected 128-unit budget is lower than the planned 1024-unit long-run experiment; direct 256 was evaluated only on development. No larger run is justified if the smaller candidates fail.
- Model outputs and task scores indicate actual execution success, but tests cannot cover all possible behavior. Teacher-forced CE uses known verified dev solutions for diagnostic scoring, not a deployment oracle.
- Preserve V5. Further work should localize successful repair trajectories and more specific functional subspaces, validate causal correspondence before editing, and increase the number of independent executable tasks. Compare matched native and shuffled controls before scaling. The existing V5 factual method remains valid only for its measured selected task.

## Evidence
Frozen datasets and protocol, runs/teacher_profile.json, runs/causal_report.json, runs/alignment_report.json, runs/training_selection.json, runs/dev_summary.json, runs/frozen_selection.json, runs/FINAL_REPORT.json, per-arm raw code and test receipts, runs/integrity_audit.json. All prior experiments remain unchanged.
Teacher runtime: 374.43s. Student runtime: 681.79s. Peak allocated student-stage VRAM (includes teacher final): 9023.6 MiB.

## Grader failures (sealed test)
| Arm | Parse/policy rejection | Test failure/runner error | Sandbox timeout |
|---|---:|---:|---:|
| original | 11 | 10 | 0 |
| v5 | 10 | 11 | 0 |
| projected_refined | 7 | 19 | 0 |
| shuffled_refined | 10 | 16 | 0 |
| native_refined | 7 | 18 | 0 |
| direct128 | 13 | 11 | 0 |
| teacher | 6 | 7 | 0 |

## Fresh-process replay
Reconstructed compact patches: {'v5': {'exact': 8, 'total': 8, 'patch_hash': 'd02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960'}, 'projected_refined': {'exact': 8, 'total': 8, 'patch_hash': 'dc83493d87cb32135f7363c8dd25ec5c015b4ca92a605390de22fc2ca04657c5'}, 'direct128': {'exact': 8, 'total': 8, 'patch_hash': 'b227f1deb3de2026d8b95d5423ace45095d91db74a23ab637387524fc67b1aa1'}}. All exact: True. V5 restored in memory: True. No rejected full checkpoint exported.
