# V26 independent promotion check

V26 remained an experimental candidate after the independent test. V21 with the exact calculator solved **74/200** fresh problems. Frozen Qwen3.5-9B with the certificate prompt solved **73/200**. The paired difference was **+0.5 percentage points**, with a 95% interval of **−7.0 to +8.5 points**. The gate required a gain of at least five points and a positive lower bound. Neither criterion passed. [Protocol](evidence/confirmation/protocol.json) · [Paired scorecard](evidence/confirmation/summary.json) · [Decision](promotion.json)

| Condition | Scheduling | Transfers | Fractions | Linear systems | Total | Reached cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Qwen3.5-9B, certificate prompt | 27/50 | 21/50 | 24/50 | 1/50 | 73/200 | 86/200 |
| V21, exact calculator | 19/50 | 37/50 | 3/50 | 15/50 | 74/200 | 108/200 |

The two conditions used the same 200 cases and a maximum of **2,048 generated tokens per problem**. Follow-up tokens count toward the candidate's total. Each arm ran in greedy BF16 on an RTX 3090. The certificate prompt was declared in advance because it was the strongest frozen-9B prompt in V25's harder pilot. The cases were drawn from the same four synthetic families with a new seed, and their IDs are disjoint from the earlier V25 and V26 cohorts checked at setup. The paired interval resamples within task families. [Cases](evidence/confirmation/cases.json) · [Frozen-model generations](evidence/confirmation/frozen_certificate.json) · [V21 generations](evidence/confirmation/v21_exact.json)

The candidate executed 20 valid calculator requests and had enough tokens to receive 16 results. It gained most on transfers and linear systems, while the frozen model solved more scheduling and fraction cases. Those family splits describe this benchmark. [Per-family scorecard](evidence/confirmation/summary.json)

Run `python experiments/qwen35-9b-v26/verify_release.py` from the repository root to regrade both saved cohorts and reproduce the two promotion comparisons. [Reproduction instructions](README.md)
