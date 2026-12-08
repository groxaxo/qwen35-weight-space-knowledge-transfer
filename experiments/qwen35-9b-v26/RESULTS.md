# V26 results at 2,048 generated tokens

V21 with the exact calculator is a public experimental candidate. Its pilot score was 80/200 compared with 72/200 for the strongest tested direct baseline. The independent comparison also missed the promotion gate, at 74/200 versus 73/200 for frozen 9B with the certificate prompt. [Independent test](CONFIRMATION.md) [Release decision](promotion.json)

Both models completed all three conditions on one RTX 3090, with 200 identical hard problems per condition. Each attempt could generate 2,048 tokens total. Calculator follow-ups used the balance remaining after the initial answer or request. The independent audit checked all 1,200 outcome records against the frozen task list and scored answers by exact numeric equivalence. [Raw scorecard](evidence/summary.json) · [Token and calculator audit](evidence/audit.json) · [Reproduction](README.md)

| Model | Condition | Correct | Median generated tokens | Reached cap |
| --- | --- | ---: | ---: | ---: |
| Frozen Qwen3.5-9B | Direct | 72/200 | 1,654.5 | 73/200 |
| Frozen Qwen3.5-9B | Calculator available | 67/200 | 2,048 | 127/200 |
| Frozen Qwen3.5-9B | Calculator result withheld | 55/200 | 2,048 | 139/200 |
| V21 | Direct | 60/200 | 1,402.5 | 72/200 |
| V21 | Calculator available | **80/200** | 2,048 | 107/200 |
| V21 | Calculator result withheld | 58/200 | 2,048 | 131/200 |

V21 with the calculator gained **10.0 percentage points** over direct V21, with a paired 95% interval of **+2.5 to +17.5 points**. Its biggest family gain was linear systems, from 1/50 to 22/50. It gained **4.0 points** over frozen 9B's direct result, with an exploratory paired 95% interval of **−4.0 to +12.0 points**. The pilot missed the proposed promotion gate of a five-point gain over the strongest tested direct baseline and a positive paired lower bound. [V21 calculator generations](evidence/v21.calculation.json) · [Frozen direct generations](evidence/frozen.direct.json)

With the initial first turn shared, supplying a calculator result added **6.0 points** for frozen 9B and **11.0 points** for V21, with paired 95% intervals of **+3.0 to +9.5** and **+7.5 to +15.0** respectively. Frozen 9B emitted 20 valid requests, of which 19 described the right problem. V21 emitted 30 valid requests, of which 28 described the right problem. Six frozen and three V21 requests used up their output allowance before the model could receive a result. The calculator produced a correct result on 14 of the 14 delivered frozen requests and 25 of the 27 delivered V21 requests. After receiving those results, the models returned 13 and 23 correct final answers respectively. Both conditions recorded identical accuracy decisions on cases that received no calculator result. [Matched calculator audit](evidence/audit.json)

The 200 cases are newly generated instances of four existing task generators. The paired intervals resample outcomes within those families. The setup counts describe explicit tool requests. The direct responses were graded on their final answers. [Frozen case list](evidence/cases.json)
