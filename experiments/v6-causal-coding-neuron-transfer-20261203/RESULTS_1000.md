# V5 scale experiment — 1,000 factual associations
**Date:** 2026-12-03. **Status:** completed, all candidates rejected. **GPU:** RTX 3090 physical index 0 (one GPU). **Job:** 97de077f3aa1; exit 0; runtime 644.1 s.

## Reference and scope
Original V5 (`../qwen35-transfer-v5-3090-20261203`) wrote 18 selected factual associations with 378 training prompts. On 54 withheld wordings, base 8/54, teacher 42/54, V5 53/54. Perplexity on 4,911 tokens: base 16.8048, V5 17.0519 (+1.47%). Selected V5 patch `runs/v5_step350.npz`, SHA-256 d02160a06a59be3203295ccee6225c5b7ed29d8f3808343ab913f0e8dc0f3960. The successful patch changed 165,790 entries in 54 MLP units (1.51% of final-layer width), not teacher representations. No broad coding or reasoning improvement established.

This scale trial uses a different cohort, prompt format, neuron allocation, and solver implementation; it is NOT a controlled capacity curve comparing the same distribution. From 1,024 prior calibration records, select 1,000 distinct subjects (excluding prior 18 edited facts) with fixed seed. All labels are CounterFact target_true, not individually fact-checked. There are three training prompts per fact, 200 validation factual questions, 88 validation controls, 2,000 final factual questions (one English and one Spanish per association), 128 disjoint-subject final controls, 220 QA anchors and 64 raw-text anchor paragraphs. Strict exact reference labels may penalize alternative valid answers and Spanish exonyms. The test evaluates new wordings of trained associations, not independently unseen facts. Previous exposure during calibration is recorded, not hidden.

## Frozen experiment
- Base Qwen3.5-0.8B: hidden size 1024, MLP width 3584, 24 blocks.
- Teacher Qwen3.5-4B: hidden size 2560, MLP width 9216, 32 blocks.
- One key/unit per fact, final student block 23, 1000/3584 = 27.90% of its units.
- Capture: 8,361 answer/termination-token rows and 15,247 anchor-token rows; 95.36 seconds.
- GPU compensated keyed ridge: key ridge .01, value ridge .0001, total anchor weight 12, alpha 5. Gradient loss CE + 4 KL + 12 relative residual MSE. Candidate steps 350, 1000, 2000.
- Same greedy decoding, BF16; student singleton inference after batch check (2/16 output mismatches), teacher batch 16 after 0/16 mismatches. A small batch equivalence probe is not proof of equivalence on every item.
- Validation gates: edited recall improves over base; control accuracy within 5 percentage points of base; perplexity <=1.05 times base. The selected best diagnostic candidate is evaluated even if rejected; promotion requires validation AND final gates.

## Measured validation
| Candidate | Fact questions | Controls | PPL |
|---|---:|---:|---:|
| Original | 75/200 | 17/88 | 18.4004 |
| 350 | 22/200 | 2/88 | 30258.9116 |
| 1000 | 22/200 | 0/88 | 232906.3964 |
| 2000 | 35/200 | 1/88 | 41660.9162 |

All nine candidate/gate combinations failed. Step 2000 selected as best-recall diagnostic only; no promotion.

## Final measured results
| Arm | English | Spanish | All fact prompts | Unrelated controls | PPL |
|---|---:|---:|---:|---:|---:|
| Base 0.8B | 361/1000 | 94/1000 | 455/2000 (22.75%) | 36/128 | 16.8048 |
| Edited 0.8B | 151/1000 | 154/1000 | 305/2000 (15.25%) | 6/128 | 56760.1960 |
| Teacher 4B | 555/1000 | 130/1000 | 685/2000 (34.25%) | 51/128 | 8.9955 |

Fact-level both wordings correct: 76, 89, 119 respectively. At least one correct: 379, 216, 566 respectively. Edited factual prompt recoveries=184, regressions=334, net=-150. Unrelated recoveries=2, regressions=32. Teacher-known/base-missed cohort (teacher both correct, base both wrong): 57 distinct associations; edited recovered 3 in at least one wording, 0 in both. These are retrospective teacher-consistent labels, not an independent factual validation or evidence of teacher representation transfer.

## Numerical diagnosis (measured tensors)
| Metric | V5 reference (54 units) | 1000-unit initial bank | 1000-unit step 2000 |
|---|---:|---:|---:|
| Down-projection RMS | 0.06234093 | 3.79022479 | 3.04348278 |
| Maximum absolute down weight | 0.5 | 90 | 85.5 |
| Median down-column norm ratio vs original selected unit | 6.6282 | 126.0291 | 88.3991 |
| p99 down-column norm ratio | 17.1259 | 1665.9631 | 1410.1186 |

Initial gate/up RMS only 0.0007573; fitted down weights are already extreme before gradient refinement. The regularized value system had absolute ridge 1.615e-9, resulting from its small feature scale. Final relative anchor-residual error remained very high. These observations support an ill-conditioned/poorly scaled inverse and native-unit removal/interference as likely causes, but do not isolate their causal effects; different task distributions and implementation changes are confounders. No evidence that 1000 facts intrinsically exceed the model's storage capacity. Do not infer a hard neuron-count limit from this one run.

## Artifacts and integrity
Source: build_data.py, run_scale.py, protocol.json, fact_manifest.json, training.json, validation.json, sealed_test.json. Evidence: runs/capture_receipt.json, runs/compiler.json, runs/initial_bank.npz, runs/optimization.json, runs/step{350,1000,2000}.npz, runs/frozen_selection.json, runs/validation_*.json, runs/final_{base,edited,teacher}.json and runs/FINAL_REPORT.json.
Selected diagnostic patch SHA-256 af1ba744997e64e604ac33654002e6201936e0a21f1d3cd2cbc23fad4b01799c.
Final result hashes, selected patch hash and all four frozen dataset hashes verified again on 2026-12-03. Both original model files unchanged. No production service or model replaced, no failed checkpoint exported. GPU released after run.

## Decision
Reject all 1000-fact patches. Preserve successful V5 as reference. Next trial should use measured teacher coding capability, causal component attribution, cross-size input/output alignment, distributed sparse weight writes, native-weight compensation, explicit norm and behavioral constraints, and matched teacher-free/output-only controls. See sibling `qwen35-coding-neuron-transfer-v6/PROPOSAL.md`. No V6 measurements exist yet.
