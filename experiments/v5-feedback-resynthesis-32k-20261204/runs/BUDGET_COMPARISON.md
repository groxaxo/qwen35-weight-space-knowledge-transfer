# 512-token versus 32k development comparison

Both runs are complete and their recorded receipts, public selections, hashes, and generation accounting passed this independent CPU analysis. **This is a development-only comparison on the same 20 task families.**

Generation limits: 512 versus 32,768 new tokens per attempt; up to 98,304 across three workflow attempts.

## Selected outcomes by arm

Public success means all three public checks pass. Full success additionally requires all four withheld checks. Wins and losses below compare 32k with 512 on the same task; intervals are paired task-bootstrap intervals.

| Arm | Public 512 / 32k | Full 512 / 32k | Full wins / losses | Delta pp | 95% CI pp | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| original_factorial_fresh_none | 1/20 / 1/20 | 1/20 / 1/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_fresh_feedback | 0/20 / 0/20 | 0/20 / 0/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_anchored_none | 2/20 / 2/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_anchored_feedback | 2/20 / 2/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_fresh_none | 3/20 / 3/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_fresh_feedback | 1/20 / 1/20 | 0/20 / 0/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_anchored_none | 1/20 / 1/20 | 1/20 / 1/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_anchored_feedback | 1/20 / 1/20 | 0/20 / 0/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| original_workflow_feedback | 5/20 / 5/20 | 4/20 / 4/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| original_workflow_restart | 2/20 / 2/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_workflow_feedback | 3/20 / 3/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| v5_workflow_restart | 3/20 / 3/20 | 2/20 / 2/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |
| teacher_factorial_fresh_feedback | 13/20 / 13/20 | 13/20 / 13/20 | 0 / 0 | +0.0 | [0.0, 0.0] | 1 |

### Public-outcome paired statistics

| Arm | Wins / losses / ties | Delta pp | 95% CI pp | Exact McNemar p |
| --- | ---: | ---: | --- | ---: |
| original_factorial_fresh_none | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_fresh_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_anchored_none | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| original_factorial_anchored_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_fresh_none | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_fresh_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_anchored_none | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_factorial_anchored_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| original_workflow_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| original_workflow_restart | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_workflow_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| v5_workflow_restart | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |
| teacher_factorial_fresh_feedback | 0 / 0 / 20 | +0.0 | [0.0, 0.0] | 1 |

## Physical generation accounting

Shared workflow initials are counted once. Distinct factorial or retry calls are retained even when their outputs are identical.

| Metric | 512 | 32k |
| --- | ---: | ---: |
| logical candidate uses | 411 | 411 |
| physical generated candidates | 371 | 371 |
| shared initial uses removed | 40 | 40 |
| model generate calls from complete batch sizes | 236 | 236 |
| over 512 output tokens | 0 | 12 |
| deduplicated allocated generation seconds | 787.17 | 5,075.83 |
| runner wall seconds | 981.56 | 5,291.01 |
| reported peak allocated mib | 8,438.39 | 8,438.39 |
| stop: eos | 360 | 365 |
| stop: token_cap | 11 | 6 |
| stop: other_stop | 0 | 0 |
| output tokens: total | 70,872 | 265,487 |
| output tokens: median | 181 | 181 |
| output tokens: p95 | 398.50 | 435.50 |
| output tokens: max | 512 | 32,768 |
| input tokens: total | 101,138 | 101,118 |
| input tokens: median | 254 | 254 |
| input tokens: p95 | 409.00 | 408.50 |
| input tokens: max | 492 | 492 |
| decoded raw characters: total | 280,656 | 970,689 |
| decoded raw characters: median | 729 | 729 |
| decoded raw characters: p95 | 1,680.50 | 1,763.50 |
| decoded raw characters: max | 2,294 | 145,734 |
| extracted source characters: total | 278,605 | 968,610 |
| extracted source characters: median | 719 | 719 |
| extracted source characters: p95 | 1,674.50 | 1,750.50 |
| extracted source characters: max | 2,295 | 145,735 |

## Source-cap compatibility

The admissible extracted source grew from 12,000 to 262,144 characters. The counts below measure observed exposure. Replacing a long candidate's receipt with an old-gate rejection could change subsequent feedback and stopping, so this is not a reconstructed old-gate workflow.

| Physical candidate measure | 512 | 32k |
| --- | ---: | ---: |
| extracted sources over old limit | 0 | 6 |
| over old limit and code valid | 0 | 3 |
| over old limit and public pass | 0 | 0 |

| 32k arm | Long selected candidates | Public successes | Full successes |
| --- | ---: | ---: | ---: |
| original_factorial_fresh_feedback | 1 | 0 | 0 |
| original_factorial_anchored_none | 1 | 0 | 0 |
| v5_factorial_fresh_none | 1 | 0 | 0 |
| v5_factorial_fresh_feedback | 2 | 0 | 0 |
| v5_factorial_anchored_none | 1 | 0 | 0 |

## Matched physical outputs

Comparisons use stripped decoded Unicode strings, not token IDs. A string prefix is consistent with continuation but cannot prove identical first-512-token generation. Changes to feedback can change later prompts. Distinct calls with identical output hashes remain distinct physical candidates.

| Stratum | Matched | Identical raw | Changed raw | Old cap then >512 tokens |
| --- | ---: | ---: | ---: | ---: |
| all matched | 371 | 357 | 14 | 11 |
| matched prompt seed sampling batch | 367 | 356 | 11 | 11 |
| changed prompt or seed or sampling or batch | 4 | 1 | 3 | 0 |

Baseline-only physical keys: 0. 32k-only physical keys: 0.

Decoded-text relations among all matched keys:

- baseline is proper prefix: 11.
- divergent: 3.
- equal: 357.

## Actual workflow paths

Each token list records the generated-token length of every attempt actually made. Public-count lists show passes out of three. The selected attempt is chosen by the frozen public policy; full success is checked afterward.

### original_workflow_feedback

| Task | Attempt tokens 512 → 32k | Public counts 512 → 32k | Selected 512 → 32k | Full 512 → 32k |
| --- | --- | --- | ---: | --- |
| fr-pilot-allocate_shares | [185, 332, 155] → [185, 332, 155] | [1, 0, 0] → [1, 0, 0] | 1 → 1 | False → False |
| fr-pilot-circular_distance_sum | [244, 244, 393] → [244, 244, 393] | [2, 2, 3] → [2, 2, 3] | 3 → 3 | False → False |
| fr-pilot-coalesce_sensor_runs | [206, 392, 292] → [206, 392, 292] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-compress_sparse_pages | [207, 228, 217] → [207, 228, 217] | [1, 2, 1] → [1, 2, 1] | 2 → 2 | False → False |
| fr-pilot-decode_delta_samples | [79, 231, 213] → [79, 231, 213] | [2, 0, 3] → [2, 0, 3] | 3 → 3 | True → True |
| fr-pilot-join_time_slots | [101, 176, 76] → [101, 176, 76] | [1, 0, 2] → [1, 0, 2] | 3 → 3 | False → False |
| fr-pilot-net_invoice_cents | [111, 189, 385] → [111, 189, 385] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-normalize_measurements | [182, 152, 284] → [182, 152, 284] | [2, 1, 2] → [2, 1, 2] | 1 → 1 | False → False |
| fr-pilot-pairwise_overlap_flags | [456, 228, 105] → [456, 228, 105] | [1, 2, 2] → [1, 2, 2] | 2 → 2 | False → False |
| fr-pilot-parse_run_lengths | [201] → [201] | [3] → [3] | 1 → 1 | True → True |
| fr-pilot-quote_aware_fields | [512, 452, 238] → [568, 434, 614] | [0, 0, 1] → [0, 0, 0] | 3 → 2 | False → False |
| fr-pilot-reorder_priority_batches | [238, 232, 179] → [238, 232, 179] | [2, 1, 3] → [2, 1, 3] | 3 → 3 | True → True |
| fr-pilot-rolling_peak_indices | [512, 328, 155] → [619, 450, 155] | [0, 2, 2] → [2, 2, 2] | 2 → 1 | False → False |
| fr-pilot-rotate_ring_window | [194, 240, 323] → [194, 240, 323] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-schedule_retry_slots | [155, 160, 217] → [155, 160, 217] | [1, 1, 3] → [1, 1, 3] | 3 → 3 | True → True |
| fr-pilot-settle_ledger | [230, 196, 142] → [230, 196, 142] | [2, 2, 0] → [2, 2, 0] | 1 → 1 | False → False |
| fr-pilot-sparse_dot_pairs | [64, 224, 43] → [64, 224, 43] | [1, 2, 2] → [1, 2, 2] | 2 → 2 | False → False |
| fr-pilot-stable_label_union | [208, 209, 140] → [208, 209, 140] | [1, 2, 2] → [1, 2, 2] | 2 → 2 | False → False |
| fr-pilot-stable_mode_windows | [295, 232, 344] → [295, 232, 344] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-unbilled_intervals | [292, 287, 210] → [292, 287, 210] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |

### original_workflow_restart

| Task | Attempt tokens 512 → 32k | Public counts 512 → 32k | Selected 512 → 32k | Full 512 → 32k |
| --- | --- | --- | ---: | --- |
| fr-pilot-allocate_shares | [185, 220, 224] → [185, 220, 224] | [1, 0, 1] → [1, 0, 1] | 1 → 1 | False → False |
| fr-pilot-circular_distance_sum | [244, 203, 189] → [244, 203, 189] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-coalesce_sensor_runs | [206, 240, 319] → [206, 240, 319] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-compress_sparse_pages | [207, 512, 183] → [207, 596, 183] | [1, 0, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-decode_delta_samples | [79, 274, 164] → [79, 274, 164] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-join_time_slots | [101, 85, 310] → [101, 85, 310] | [1, 1, 0] → [1, 1, 0] | 1 → 1 | False → False |
| fr-pilot-net_invoice_cents | [111, 96, 220] → [111, 96, 220] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-normalize_measurements | [182, 143, 233] → [182, 143, 233] | [2, 0, 3] → [2, 0, 3] | 3 → 3 | True → True |
| fr-pilot-pairwise_overlap_flags | [456, 332, 182] → [456, 332, 182] | [1, 2, 2] → [1, 2, 2] | 2 → 2 | False → False |
| fr-pilot-parse_run_lengths | [201] → [201] | [3] → [3] | 1 → 1 | True → True |
| fr-pilot-quote_aware_fields | [512, 248, 512] → [568, 248, 754] | [0, 0, 0] → [0, 0, 0] | 2 → 2 | False → False |
| fr-pilot-reorder_priority_batches | [238, 224, 135] → [238, 224, 135] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-rolling_peak_indices | [512, 390, 488] → [619, 390, 488] | [0, 2, 2] → [2, 2, 2] | 2 → 1 | False → False |
| fr-pilot-rotate_ring_window | [194, 188, 272] → [194, 188, 272] | [1, 1, 0] → [1, 1, 0] | 1 → 1 | False → False |
| fr-pilot-schedule_retry_slots | [155, 243, 158] → [155, 243, 158] | [1, 0, 0] → [1, 0, 0] | 1 → 1 | False → False |
| fr-pilot-settle_ledger | [230, 186, 111] → [230, 186, 111] | [2, 2, 1] → [2, 2, 1] | 1 → 1 | False → False |
| fr-pilot-sparse_dot_pairs | [64, 155, 62] → [64, 155, 62] | [1, 0, 2] → [1, 0, 2] | 3 → 3 | False → False |
| fr-pilot-stable_label_union | [208, 62, 146] → [208, 62, 146] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-stable_mode_windows | [295, 304, 512] → [295, 304, 622] | [1, 2, 0] → [1, 2, 2] | 2 → 2 | False → False |
| fr-pilot-unbilled_intervals | [292, 206, 372] → [292, 206, 372] | [1, 0, 1] → [1, 0, 1] | 1 → 1 | False → False |

### v5_workflow_feedback

| Task | Attempt tokens 512 → 32k | Public counts 512 → 32k | Selected 512 → 32k | Full 512 → 32k |
| --- | --- | --- | ---: | --- |
| fr-pilot-allocate_shares | [211, 300, 92] → [211, 300, 92] | [1, 0, 1] → [1, 0, 1] | 1 → 1 | False → False |
| fr-pilot-circular_distance_sum | [201] → [201] | [3] → [3] | 1 → 1 | False → False |
| fr-pilot-coalesce_sensor_runs | [206, 296, 441] → [206, 296, 441] | [2, 1, 1] → [2, 1, 1] | 1 → 1 | False → False |
| fr-pilot-compress_sparse_pages | [218, 259] → [218, 259] | [1, 3] → [1, 3] | 2 → 2 | True → True |
| fr-pilot-decode_delta_samples | [73, 270, 196] → [73, 270, 196] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-join_time_slots | [80, 186, 65] → [80, 186, 65] | [2, 0, 0] → [2, 0, 0] | 1 → 1 | False → False |
| fr-pilot-net_invoice_cents | [105, 81, 484] → [105, 81, 484] | [1, 1, 0] → [1, 1, 0] | 1 → 1 | False → False |
| fr-pilot-normalize_measurements | [203, 132, 99] → [203, 132, 99] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-pairwise_overlap_flags | [289, 108, 172] → [289, 108, 172] | [2, 2, 3] → [2, 2, 3] | 3 → 3 | True → True |
| fr-pilot-parse_run_lengths | [173, 222, 181] → [173, 222, 181] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-quote_aware_fields | [390, 272, 155] → [390, 272, 155] | [0, 0, 1] → [0, 0, 1] | 3 → 3 | False → False |
| fr-pilot-reorder_priority_batches | [289, 252, 177] → [289, 252, 177] | [1, 0, 2] → [1, 0, 2] | 3 → 3 | False → False |
| fr-pilot-rolling_peak_indices | [316, 182, 250] → [316, 182, 250] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-rotate_ring_window | [207, 231, 271] → [207, 231, 271] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-schedule_retry_slots | [282, 394, 365] → [282, 394, 365] | [0, 1, 0] → [0, 1, 0] | 2 → 2 | False → False |
| fr-pilot-settle_ledger | [111, 116, 102] → [111, 116, 102] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-sparse_dot_pairs | [61, 249, 155] → [61, 249, 155] | [2, 2, 1] → [2, 2, 1] | 1 → 1 | False → False |
| fr-pilot-stable_label_union | [159, 62, 141] → [159, 62, 141] | [2, 1, 2] → [2, 1, 2] | 1 → 1 | False → False |
| fr-pilot-stable_mode_windows | [460, 281, 332] → [460, 281, 332] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-unbilled_intervals | [295, 267, 52] → [295, 267, 52] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |

### v5_workflow_restart

| Task | Attempt tokens 512 → 32k | Public counts 512 → 32k | Selected 512 → 32k | Full 512 → 32k |
| --- | --- | --- | ---: | --- |
| fr-pilot-allocate_shares | [211, 255, 155] → [211, 255, 155] | [1, 0, 1] → [1, 0, 1] | 1 → 1 | False → False |
| fr-pilot-circular_distance_sum | [201] → [201] | [3] → [3] | 1 → 1 | False → False |
| fr-pilot-coalesce_sensor_runs | [206, 392, 304] → [206, 392, 304] | [2, 1, 3] → [2, 1, 3] | 3 → 3 | True → True |
| fr-pilot-compress_sparse_pages | [218, 297, 220] → [218, 297, 220] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-decode_delta_samples | [73, 182, 176] → [73, 182, 176] | [2, 0, 2] → [2, 0, 2] | 1 → 1 | False → False |
| fr-pilot-join_time_slots | [80, 174, 173] → [80, 174, 173] | [2, 1, 1] → [2, 1, 1] | 1 → 1 | False → False |
| fr-pilot-net_invoice_cents | [105, 104, 243] → [105, 104, 243] | [1, 0, 1] → [1, 0, 1] | 1 → 1 | False → False |
| fr-pilot-normalize_measurements | [203, 93, 99] → [203, 93, 99] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-pairwise_overlap_flags | [289, 103, 302] → [289, 103, 302] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-parse_run_lengths | [173, 124, 184] → [173, 124, 184] | [1, 1, 3] → [1, 1, 3] | 3 → 3 | True → True |
| fr-pilot-quote_aware_fields | [390, 437, 146] → [390, 437, 146] | [0, 0, 1] → [0, 0, 1] | 3 → 3 | False → False |
| fr-pilot-reorder_priority_batches | [289, 213, 222] → [289, 213, 222] | [1, 1, 2] → [1, 1, 2] | 3 → 3 | False → False |
| fr-pilot-rolling_peak_indices | [316, 398, 399] → [316, 398, 399] | [2, 2, 2] → [2, 2, 2] | 1 → 1 | False → False |
| fr-pilot-rotate_ring_window | [207, 196, 212] → [207, 196, 212] | [2, 1, 1] → [2, 1, 1] | 1 → 1 | False → False |
| fr-pilot-schedule_retry_slots | [282, 256, 146] → [282, 256, 146] | [0, 1, 2] → [0, 1, 2] | 3 → 3 | False → False |
| fr-pilot-settle_ledger | [111, 179, 106] → [111, 179, 106] | [2, 1, 1] → [2, 1, 1] | 1 → 1 | False → False |
| fr-pilot-sparse_dot_pairs | [61, 165, 101] → [61, 165, 101] | [2, 1, 0] → [2, 1, 0] | 1 → 1 | False → False |
| fr-pilot-stable_label_union | [159, 62, 273] → [159, 62, 273] | [2, 1, 2] → [2, 1, 2] | 1 → 1 | False → False |
| fr-pilot-stable_mode_windows | [460, 217, 301] → [460, 217, 301] | [1, 1, 1] → [1, 1, 1] | 1 → 1 | False → False |
| fr-pilot-unbilled_intervals | [295, 241, 150] → [295, 241, 150] | [1, 1, 0] → [1, 1, 0] | 1 → 1 | False → False |

## Interpretation limits

- Repeated evaluation of the same 20 development families is not independent confirmation.
- Full success requires all three public and all four withheld checks for the public-selected candidate; these fixed checks do not establish general correctness.
- Each arm is paired by task. Arms are dependent and must not be pooled as 260 independent observations.
- McNemar p-values and paired percentile-bootstrap intervals are exploratory and unadjusted for multiple comparisons.
- The source-character cap also changes from 12000 to 262144. Selected successes over the old cap expose this compatibility change; observed histories cannot establish a counterfactual feedback policy under the old gate.
- Decoded-text prefixes cannot certify token-prefix identity; original generated token IDs were not retained.
- Physical counts deduplicate only explicitly reused workflow initials. Recorded output-token counts include EOS but exclude padding after EOS; they are not GPU FLOP estimates.
- Generation time sums deduplicated per-candidate allocated batch time, not repeated whole-batch time. Runner wall time includes other work.
- The analyzer verifies stored receipts and hashes; it does not reexecute generated code or independently rehash checkpoint weight files.
- This rerun creates no new weight-transfer method, donor mapping, weight patch, or independent V11 result.

## Reproducibility

- Paired bootstrap: 10,000 resamples; base seed 20261204; stable SHA-256-derived per-arm/outcome seeds.
- Full hashes of every consumed run artifact and the analysis script are in the JSON report.
- Detailed per-candidate raw comparisons, source lengths, workflow receipts, and winning/losing task IDs are in the JSON report.
