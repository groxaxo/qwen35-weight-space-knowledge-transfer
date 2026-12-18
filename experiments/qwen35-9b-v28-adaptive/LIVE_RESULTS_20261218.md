# V28-A — Final measured adaptive-consensus results (2026-12-18)

**Completed: 10/10 independent live arms, both isolated jobs exited 0. Registered primary gate: FAIL. No promotion or production changes.**

## Verification and registered design

The registration committed before inference was byte-identical to the local registration and matched all ten arm receipts. All receipt model-manifest hashes, recorded runtime versions and engine settings matched; 65 listed batch files (7 per structured arm, 6 per standard arm) were present. The original scorer was rerun in the pinned Python environment and produced a byte-identical aggregate report, validating question/key digests, 240 unique registered IDs per arm, parser outputs, routing decisions and input/output token totals. All ten raw telemetry files were independently integrated again and their counts, peak memory, power, time span and energy reconciled. No missing power or memory samples and no reported telemetry error. Normal engine shutdown followed completion. No new inference was performed during verification.

Frozen Qwen3.5-9B BF16; one RTX 3090 per prompt style; max 48 sequences and 8,192 batched tokens; max sequence length 4,096; output cap 2,048; eager mode, no prefix caching, chunked prefill, no-thinking template. Runtime: vLLM 0.1.dev26393+gf247de72b, PyTorch 2.14.0+cu132, Transformers 5.24.1, NumPy 2.3.5. Same 240 synthetic items (40 per family) per arm, seed 28121801; zero exact ID overlap with the archived and regenerated development panels by registration. Adaptive strict-parse length thresholds fixed at 768 structured and 512 standard, calibrated on historical fresh only.

Primary: structured adaptive vs fixed3, family-stratified paired bootstrap (20,000 replicates, pointwise 95% CI), lower bound strictly greater than -2 percentage points (pp) and at least 10% generated-token savings. All other comparisons, including vs single, are exploratory.

## Independent live generation: accuracy and token cost

### Structured

| Policy | Correct / 240 | Accuracy | Delta vs fixed3 (pp) | 95% CI vs fixed3 | Delta vs single (pp) | 95% CI vs single | Output tokens | Input tokens | Output saved vs fixed3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 158 | 65.83% | +0.00 | [+0.00, +0.00] | +11.25 | [+5.83, +16.67] | 1,029,590 | 163,932 | 0.00% |
| adaptive | 158 | 65.83% | +0.00 | [-3.75, +3.75] | +11.25 | [+6.25, +16.25] | 821,505 | 126,144 | 20.21% |
| conditional3 | 166 | 69.17% | +3.33 | [-1.25, +7.92] | +14.58 | [+10.00, +19.17] | 830,803 | 130,679 | 19.31% |
| retry_parseable | 148 | 61.67% | -4.17 | [-8.75, +0.42] | +7.08 | [+2.92, +11.25] | 512,216 | 73,381 | 50.25% |
| single | 131 | 54.58% | -11.25 | [-16.67, -5.83] | +0.00 | [+0.00, +0.00] | 331,340 | 54,644 | 67.82% |

| Policy | Attempts | Skipped second | Skipped third | Wins/losses vs fixed3 | Changed answers vs fixed3 | Deduction /40 | Paths /40 | Rules /40 | Sequence /40 | Spatial /40 | Trace /40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 720 | 0 | 0 | 0/0 | 0 | 35 | 8 | 31 | 33 | 27 | 24 |
| adaptive | 557 | 22 | 141 | 12/12 | 26 | 36 | 5 | 31 | 30 | 32 | 24 |
| conditional3 | 577 | 0 | 143 | 20/12 | 35 | 38 | 5 | 34 | 33 | 31 | 25 |
| retry_parseable | 334 | 186 | 200 | 13/23 | 43 | 34 | 7 | 25 | 28 | 29 | 25 |
| single | 240 | 240 | 240 | 12/39 | 60 | 26 | 2 | 22 | 26 | 29 | 26 |

### Standard

| Policy | Correct / 240 | Accuracy | Delta vs fixed3 (pp) | 95% CI vs fixed3 | Delta vs single (pp) | 95% CI vs single | Output tokens | Input tokens | Output saved vs fixed3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 156 | 65.00% | +0.00 | [+0.00, +0.00] | +8.75 | [+5.00, +12.92] | 1,001,646 | 114,972 | 0.00% |
| adaptive | 150 | 62.50% | -2.50 | [-5.83, +0.83] | +6.25 | [+2.50, +10.00] | 823,074 | 91,480 | 17.83% |
| conditional3 | 152 | 63.33% | -1.67 | [-5.42, +2.08] | +7.08 | [+2.92, +11.25] | 823,605 | 92,104 | 17.77% |
| retry_parseable | 150 | 62.50% | -2.50 | [-6.67, +1.67] | +6.25 | [+2.92, +10.00] | 482,773 | 49,271 | 51.80% |
| single | 135 | 56.25% | -8.75 | [-12.92, -5.00] | +0.00 | [+0.00, +0.00] | 333,309 | 38,324 | 66.72% |

| Policy | Attempts | Skipped second | Skipped third | Wins/losses vs fixed3 | Changed answers vs fixed3 | Deduction /40 | Paths /40 | Rules /40 | Sequence /40 | Spatial /40 | Trace /40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 720 | 0 | 0 | 0/0 | 0 | 34 | 12 | 32 | 30 | 39 | 9 |
| adaptive | 574 | 4 | 142 | 6/12 | 26 | 33 | 12 | 30 | 27 | 38 | 10 |
| conditional3 | 579 | 0 | 141 | 8/12 | 27 | 30 | 13 | 30 | 30 | 39 | 10 |
| retry_parseable | 320 | 192 | 208 | 11/17 | 34 | 33 | 13 | 30 | 27 | 39 | 8 |
| single | 240 | 240 | 240 | 2/23 | 30 | 30 | 9 | 30 | 22 | 39 | 5 |

## Independent live generation: timing and board telemetry

Wall and batch latency are seconds; p50/p95 are across whole batches (not individual requests or TTFT). Throughput is output tokens per wall second, including all rounds; questions/s counts finished tasks. Memory is total board used MiB, not allocator-only. Power is sampled time-weighted mean and observed peak; energy is estimated from trapezoidal integration, Wh = J/3600. Nominal sampling wait is 0.5 s plus query overhead. Model load and per-arm smoke test are excluded.

### Structured

| Policy | Wall s | Batch p50 s | Batch p95 s | Output tok/s | Questions/s | Peak MiB | Mean W | Peak W | Energy Wh | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 2203.12 | 289.16 | 458.55 | 467.33 | 0.1089 | 23,081 | 229.60 | 234.93 | 140.50 | 4,078 |
| adaptive | 1880.87 | 231.11 | 407.89 | 436.77 | 0.1276 | 22,373 | 229.66 | 230.98 | 119.99 | 3,484 |
| conditional3 | 1895.81 | 242.54 | 403.32 | 438.23 | 0.1266 | 22,162 | 229.64 | 232.11 | 120.93 | 3,509 |
| retry_parseable | 1484.10 | 203.17 | 380.65 | 345.14 | 0.1617 | 22,377 | 229.53 | 231.44 | 94.62 | 2,745 |
| single | 673.97 | 87.13 | 140.18 | 491.62 | 0.3561 | 22,162 | 229.63 | 230.76 | 42.99 | 1,249 |

### Standard

| Policy | Wall s | Batch p50 s | Batch p95 s | Output tok/s | Questions/s | Peak MiB | Mean W | Peak W | Energy Wh | Samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 1618.35 | 252.85 | 387.19 | 618.93 | 0.1483 | 23,040 | 229.64 | 233.16 | 103.23 | 2,995 |
| adaptive | 1520.48 | 235.61 | 349.33 | 541.33 | 0.1578 | 23,040 | 229.60 | 231.92 | 96.97 | 2,814 |
| conditional3 | 1464.77 | 228.42 | 343.62 | 562.28 | 0.1638 | 23,040 | 229.63 | 232.13 | 93.43 | 2,713 |
| retry_parseable | 1128.76 | 194.12 | 276.96 | 427.70 | 0.2126 | 23,040 | 229.67 | 231.46 | 72.01 | 2,088 |
| single | 531.66 | 82.07 | 125.63 | 626.92 | 0.4514 | 23,040 | 229.64 | 230.65 | 33.91 | 987 |

### Primary gate and practical comparisons

- **Structured adaptive:** 158/240 vs 158/240 fixed3 and 131/240 single. Output savings 20.21%, input savings 23.05%, wall savings 14.63%, board energy savings 14.60% vs fixed3. Versus single: 2.48x output tokens, 2.79x wall time, 2.79x board energy.
- **Standard adaptive:** 150/240 vs 156/240 fixed3 and 135/240 single. Output savings 17.83%, input savings 20.43%, wall savings 6.05%, board energy savings 6.06% vs fixed3. Versus single: 2.47x output tokens, 2.86x wall time, 2.86x board energy.

Structured adaptive tied fixed3 at 158/240 (65.83%); 12 wins and 12 losses, 26 changed answers, paired CI [-3.75, +3.75] pp. The token gate passes (20.21%), but the lower CI bound fails the strict -2 pp margin. Equal observed accuracy is not proof of noninferiority. Structured conditional3 was the strongest observed arm (166/240, 69.17%; +3.33 pp, CI [-1.25, +7.92]), saving 19.31% output tokens; exploratory only, not the registered primary and not grounds for promotion. Standard adaptive was 150/240 vs fixed3 156/240, with lower CI -5.83 pp. Adaptive skipped only 22 structured and 4 standard second attempts; extra output savings over live conditional3 were about 1.12% and 0.06% respectively, with different generated draws. Retry_parseable saved roughly half the fixed3 output but lost accuracy versus fixed3; it improved on single in both styles. Single remained fastest and lowest energy.

## Counterfactual replay — not live timing/power

Replaying the new fixed3 outputs with the same saved draws isolates routing behavior. No new GPU measurement, latency, throughput, VRAM, power or energy is inferred from replay. Conditional3 reproduces exactly the fixed3 answer for every item in both styles. Adaptive may change a vote by accepting a short parseable first answer.

### Structured

| Policy | Correct / 240 | Accuracy | Delta vs fixed3 (pp) | 95% paired CI | Output tokens | Input tokens | Output saved | Skipped second | Skipped third | Changed answers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 158 | 65.83% | +0.00 | [+0.00, +0.00] | 1,029,590 | 163,932 | 0.00% | 0 | 0 | 0 |
| adaptive | 157 | 65.42% | -0.42 | [-1.25, +0.00] | 813,680 | 125,191 | 20.97% | 23 | 144 | 1 |
| conditional3 | 158 | 65.83% | +0.00 | [+0.00, +0.00] | 844,814 | 132,068 | 17.95% | 0 | 137 | 0 |
| retry_parseable | 154 | 64.17% | -1.67 | [-4.58, +1.25] | 517,670 | 74,271 | 49.72% | 184 | 198 | 12 |
| single | 136 | 56.67% | -9.17 | [-13.33, -5.00] | 327,633 | 54,644 | 68.18% | 240 | 240 | 36 |

### Standard

| Policy | Correct / 240 | Accuracy | Delta vs fixed3 (pp) | 95% paired CI | Output tokens | Input tokens | Output saved | Skipped second | Skipped third | Changed answers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed3 | 156 | 65.00% | +0.00 | [+0.00, +0.00] | 1,001,646 | 114,972 | 0.00% | 0 | 0 | 0 |
| adaptive | 156 | 65.00% | +0.00 | [+0.00, +0.00] | 823,496 | 91,566 | 17.79% | 4 | 141 | 0 |
| conditional3 | 156 | 65.00% | +0.00 | [+0.00, +0.00] | 828,108 | 92,466 | 17.33% | 0 | 139 | 0 |
| retry_parseable | 151 | 62.92% | -2.08 | [-4.58, +0.42] | 504,117 | 50,546 | 49.67% | 190 | 202 | 9 |
| single | 135 | 56.25% | -8.75 | [-12.92, -5.00] | 333,831 | 38,324 | 66.67% | 240 | 240 | 29 |

Historical synthetic fresh-panel replay (calibration, not held-out live): conditional3 saved 18.28% standard and 19.78% structured with unchanged votes; calibrated adaptive saved 18.66% and 24.25% with net losses of 1 and 4 correct answers, respectively. On the new shared-draw replay, structured adaptive saved 20.97% with one net lost answer (CI [-1.25, 0.00] pp); standard adaptive saved 17.79% with unchanged answers. These replay results cannot replace the registered independent-live primary test.

## Limitations and disposition

- Single panel of 240 template-generated questions, six fixed families; exact-ID separation does not rule out template or training contamination. Not a general reasoning or production workload benchmark. Family-stratified bootstrap captures paired item variation only, not variation across seeds, models, hardware, or repeated live runs. All exploratory comparisons are unadjusted for multiplicity.
- Independent live arms have different dynamic batches and can generate different answers even with seeded sampling; policy order was not randomized or replicated. Consequently conditional3 has exact equivalence only under shared draws, and the live score increase is not evidence that removing a draw causally improves accuracy. Comparisons are within each prompt style; styles used different boards and pack counts. Single-board telemetry measures total board load, not isolated model allocation or whole-system energy. No direct per-request latency, TTFT, CPU/system power, or thermal/control repeat measurements.
- A strict parser plus short completion is a heuristic, not a confidence estimate. The registered margin was not established by live data. No policy is promoted; original V28 data, model and production settings remain unchanged. Only this aggregate synthetic-results report is published; no raw prompts, generations, keys, board identifiers, host paths or logs.
