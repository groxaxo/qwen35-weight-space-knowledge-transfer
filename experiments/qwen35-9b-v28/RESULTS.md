# V28 · Reasoning and teacher alignment

## Verdict

**Three attempts improved accuracy on the new tasks.** With structured working, the frozen 9B model rose from 141/240 to 166/240. The gain was 10.4 percentage points, with a paired 95% interval of +6.7 to +14.6 points. It gained in 5 of six families and lost ground in none. On the public questions it rose from 173/200 to 175/200. That smaller effect remains uncertain.

The fresh-panel criteria were met by 9B standard vote over 9B standard and 9B structured vote over 9B structured.
No advantage met the prespecified replication rule on both panels.

The highest observed fresh score came from structured working with a vote. With three attempts each, its 15-answer lead over standard voting did not pass correction for multiple comparisons. Both votes scored 175/200 on the public questions. The structure helped especially with tracing Python code. Its single-attempt score there rose from 2/40 to 29/40, while spatial tracking fell from 40/40 to 30/40. This trade-off limits the case for adopting the longer prompt everywhere.

**V23 missed the transfer criteria.** Aligned V23 gained 12 answers over the shuffled control on the fresh panel. The adjusted p-value was 0.089. All three V23 variants scored 167/200 on the public questions. Under the same prompt, frozen 9B beat aligned V23 on both panels. The archived teacher intervention and mapped student intervention also missed their causal thresholds. The aligned, shuffled and trace-only runs use the same 235 training examples.

Every method saw the same 440 questions. The 4,400 attempts were generated with a 2,048-token cap, no tools, one question per context and a fresh answer. A vote combines the greedy attempt and two seeded samples. Each vote costs up to 6,144 output tokens. The single-attempt and vote rows share the same first attempt. Raw output totals for votes include all three attempts.

[Design and interpretation](README.md) · [Registration](run/protocol.json) · [Audit](run/audit.json) · [Per-question grades](run/scored.json) · [Full statistics](run/results.json)

## How much did voting contribute?

In a follow-up replay, taking the first parseable answer recovered 17 of the 25 extra correct responses under each prompt on the fresh panel. Voting over available answers then fixed ten more and broke two. This separates the benefit of getting another chance to finish from the smaller benefit of comparing answers. The differences are descriptive and were calculated after the registered analysis.

For a cheaper implementation, run the greedy call and one sample. Request the second sample only if both earlier answers are missing or if two valid answers disagree. With one valid answer, a third completion can only agree or lose the tie. This rule reproduced every saved vote. The cost column estimates generated tokens skipped on this replay. It does not measure a live speedup.

| Panel and prompt | Greedy | First parseable | Vote | Third calls skipped | Saved output tokens | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh standard | 126 | 143 | 151 | 145/240 | 184,658 | 18.3% |
| fresh structured | 141 | 158 | 166 | 147/240 | 203,272 | 19.8% |
| bbh standard | 172 | 174 | 175 | 178/200 | 47,856 | 21.5% |
| bbh structured | 173 | 173 | 175 | 183/200 | 94,471 | 27.0% |

[Early stopping logic](consensus.py) · [Token replay](run/consensus.json)

## 240 new questions

| System | Correct | Accuracy | Strict | Parsed | Capped attempts | Output tokens | Per question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B standard | 126/240 | 52.5% | 126 | 183 | 57 | 333,636 | 1390 |
| 9B structured | 141/240 | 58.8% | 141 | 185 | 54 | 327,321 | 1364 |
| 9B standard vote | 151/240 | 62.9% | 151 | 207 | 178 | 1,010,187 | 4209 |
| 9B structured vote | 166/240 | 69.2% | 166 | 207 | 188 | 1,027,624 | 4282 |
| V21 | 124/240 | 51.7% | 124 | 189 | 51 | 326,447 | 1360 |
| V23 aligned | 138/240 | 57.5% | 138 | 192 | 48 | 323,377 | 1347 |
| V23 traces | 124/240 | 51.7% | 124 | 192 | 48 | 317,183 | 1322 |
| V23 shuffled | 126/240 | 52.5% | 126 | 190 | 50 | 320,312 | 1335 |

Each win fixes a miss by the reference. Each loss breaks a previously correct answer. The interval and net change are in percentage points. The last columns show the strict-format net change in questions and the net change among questions with two parseable answers.

| Comparison | Wins / losses | Net | 95% interval | Raw p | Holm p | Families up | Strict net | Co-parsed net / n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B structured vs 9B standard | 50 / 35 | +6.2 | +0.0 to +12.5 | 0.0642 | 0.158 | 3 | +15 | +16 / 165 |
| 9B structured vote vs 9B standard vote | 45 / 30 | +6.2 | +0.0 to +12.9 | 0.05267 | 0.158 | 3 | +15 | +15 / 198 |
| 9B standard vote vs 9B standard | 27 / 2 | +10.4 | +6.2 to +14.6 | 8.121e-07 | 6.497e-06 | 5 | +25 | +8 / 183 |
| 9B structured vote vs 9B structured | 27 / 2 | +10.4 | +6.7 to +14.6 | 8.121e-07 | 6.497e-06 | 5 | +25 | +8 / 185 |
| V23 aligned vs 9B structured | 36 / 39 | -1.2 | -7.5 to +5.0 | 0.6778 | 0.6778 | 4 | -3 | -6 / 173 |
| V23 aligned vs V21 | 23 / 9 | +5.8 | +1.2 to +10.4 | 0.01003 | 0.06018 | 5 | +14 | +11 / 182 |
| V23 aligned vs V23 traces | 29 / 15 | +5.8 | +0.4 to +10.8 | 0.02438 | 0.09753 | 3 | +14 | +9 / 179 |
| V23 aligned vs V23 shuffled | 20 / 8 | +5.0 | +0.8 to +9.2 | 0.01785 | 0.08925 | 4 | +12 | +9 / 183 |

### Where the changes came from

A change is a different normalized answer or a switch between an answer and a miss with no parsed result. Two missing answers are tied. The last column includes both generation caps and formatting failures. These counts describe the source of wins and losses. They cannot identify the causal effect of forcing every response to finish.

| Comparison | Changes | Two parsed answers | Both parsed, wins / losses | One parsed, wins / losses |
| --- | ---: | ---: | ---: | ---: |
| 9B structured vs 9B standard | 107 | 69 | 37 / 21 | 13 / 14 |
| 9B structured vote vs 9B standard vote | 90 | 72 | 37 / 22 | 8 / 8 |
| 9B standard vote vs 9B standard | 36 | 12 | 10 / 2 | 17 / 0 |
| 9B structured vote vs 9B structured | 34 | 12 | 10 / 2 | 17 / 0 |
| V23 aligned vs 9B structured | 95 | 64 | 22 / 28 | 14 / 11 |
| V23 aligned vs V21 | 54 | 37 | 17 / 6 | 6 / 3 |
| V23 aligned vs V23 traces | 71 | 45 | 20 / 11 | 9 / 4 |
| V23 aligned vs V23 shuffled | 44 | 28 | 12 / 3 | 8 / 5 |

### Correct by family

| Family | 9B standard | 9B structured | 9B standard vote | 9B structured vote | V21 | V23 aligned | V23 traces | V23 shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deduction | 30 | 32 | 36 | 37 | 29 | 31 | 33 | 33 |
| paths | 8 | 3 | 12 | 9 | 7 | 6 | 7 | 6 |
| rules | 25 | 22 | 27 | 25 | 28 | 30 | 22 | 25 |
| sequence | 21 | 25 | 27 | 31 | 24 | 26 | 23 | 23 |
| spatial | 40 | 30 | 40 | 35 | 30 | 36 | 30 | 32 |
| trace | 2 | 29 | 9 | 29 | 6 | 9 | 9 | 7 |

Each family has 40 questions. Comparisons within a family are descriptive.

## 200 BIG-Bench Hard questions

| System | Correct | Accuracy | Strict | Parsed | Capped attempts | Output tokens | Per question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B standard | 172/200 | 86.0% | 172 | 188 | 11 | 74,256 | 371 |
| 9B structured | 173/200 | 86.5% | 173 | 192 | 8 | 116,259 | 581 |
| 9B standard vote | 175/200 | 87.5% | 175 | 191 | 31 | 222,220 | 1111 |
| 9B structured vote | 175/200 | 87.5% | 175 | 192 | 29 | 350,338 | 1752 |
| V21 | 170/200 | 85.0% | 170 | 192 | 8 | 109,847 | 549 |
| V23 aligned | 167/200 | 83.5% | 167 | 192 | 8 | 109,299 | 546 |
| V23 traces | 167/200 | 83.5% | 167 | 190 | 10 | 111,490 | 557 |
| V23 shuffled | 167/200 | 83.5% | 167 | 189 | 11 | 111,242 | 556 |

Each win fixes a miss by the reference. Each loss breaks a previously correct answer. The interval and net change are in percentage points. The last columns show the strict-format net change in questions and the net change among questions with two parseable answers.

| Comparison | Wins / losses | Net | 95% interval | Raw p | Joint Holm p | Families up | Strict net | Co-parsed net / n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B structured vs 9B standard | 8 / 7 | +0.5 | -3.5 to +4.5 | 0.5 | 1 | 2 | +1 | +0 / 188 |
| 9B structured vote vs 9B standard vote | 5 / 5 | +0.0 | -3.0 to +3.0 | 0.623 | 1 | 2 | +0 | +0 / 191 |
| 9B standard vote vs 9B standard | 5 / 2 | +1.5 | -1.0 to +4.0 | 0.2266 | 1 | 3 | +3 | +1 / 188 |
| 9B structured vote vs 9B structured | 4 / 2 | +1.0 | -1.0 to +3.5 | 0.3438 | 1 | 3 | +2 | +2 / 192 |
| V23 aligned vs 9B structured | 6 / 12 | -3.0 | -7.0 to +1.0 | 0.9519 | 1 | 1 | -6 | -6 / 192 |
| V23 aligned vs V21 | 2 / 5 | -1.5 | -4.0 to +1.0 | 0.9375 | 1 | 1 | -3 | -3 / 192 |
| V23 aligned vs V23 traces | 7 / 7 | +0.0 | -3.5 to +3.5 | 0.6047 | 1 | 2 | +0 | -1 / 189 |
| V23 aligned vs V23 shuffled | 3 / 3 | +0.0 | -2.5 to +2.5 | 0.6562 | 1 | 2 | +0 | -1 / 189 |

### Where the changes came from

A change is a different normalized answer or a switch between an answer and a miss with no parsed result. Two missing answers are tied. The last column includes both generation caps and formatting failures. These counts describe the source of wins and losses. They cannot identify the causal effect of forcing every response to finish.

| Comparison | Changes | Two parsed answers | Both parsed, wins / losses | One parsed, wins / losses |
| --- | ---: | ---: | ---: | ---: |
| 9B structured vs 9B standard | 18 | 14 | 7 / 7 | 1 / 0 |
| 9B structured vote vs 9B standard vote | 12 | 11 | 5 / 5 | 0 / 0 |
| 9B standard vote vs 9B standard | 8 | 5 | 3 / 2 | 2 / 0 |
| 9B structured vote vs 9B structured | 6 | 6 | 4 / 2 | 0 / 0 |
| V23 aligned vs 9B structured | 19 | 19 | 6 / 12 | 0 / 0 |
| V23 aligned vs V21 | 10 | 10 | 2 / 5 | 0 / 0 |
| V23 aligned vs V23 traces | 17 | 13 | 5 / 6 | 2 / 1 |
| V23 aligned vs V23 shuffled | 10 | 7 | 2 / 3 | 1 / 0 |

### Correct by family

| Family | 9B standard | 9B structured | 9B standard vote | 9B structured vote | V21 | V23 aligned | V23 traces | V23 shuffled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boolean expressions | 20 | 20 | 20 | 19 | 19 | 18 | 19 | 19 |
| causal judgement | 12 | 12 | 13 | 14 | 14 | 12 | 10 | 13 |
| dyck languages | 9 | 9 | 10 | 10 | 9 | 9 | 10 | 8 |
| formal fallacies | 19 | 20 | 19 | 20 | 19 | 19 | 19 | 19 |
| multistep arithmetic two | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| navigate | 20 | 19 | 20 | 20 | 20 | 20 | 20 | 20 |
| object counting | 20 | 20 | 20 | 20 | 19 | 20 | 19 | 19 |
| sports understanding | 15 | 15 | 15 | 14 | 14 | 13 | 13 | 13 |
| web of lies | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| word sorting | 17 | 18 | 18 | 18 | 16 | 16 | 17 | 16 |

Each family has 20 questions. Comparisons within a family are descriptive.

## Limits on interpretation

The question-level intervals sample within the chosen families. The public set can appear in model pretraining. Fresh task instances share templates. The checkpoint arms each have one training seed. A higher score from voting concerns extra inference. A prompt effect does not change the underlying model. Neither alone establishes weight transfer.

## Earlier 64 math pairs

This diagnostic measures next-token preferences at two provided prefixes per pair. All 128 preferences concern a restricted choice between the two divergent tokens. These probes were previously used for V23 checks. They are separate from the new open-answer evaluations.

Replay used CPU, BF16 with FP32 linear accumulation. Of 128 parent margins, 37 were identical to the archived V21 margins. The correlation was 0.9993. The mean absolute difference was 0.0957 logits with 4 sign or tie changes.

| Checkpoint | Preferred correct token / 128 | Both sides / 64 | Ties | Mean signed margin | Update cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| V21 | 103 | 40 | 1 | 2.5103 | — |
| V23 aligned | 103 | 40 | 2 | 2.5088 | -0.0177 |
| V23 traces | 102 | 39 | 2 | 2.4927 | -0.0031 |
| V23 shuffled | 103 | 40 | 1 | 2.5098 | -0.0012 |

| Aligned comparison | Mean change | Paired 95% interval | Adjusted lower bound |
| --- | ---: | ---: | ---: |
| cosine vs traces | -0.0146 | -0.0616 to +0.0330 | -0.0687 |
| margin vs traces | +0.0161 | +0.0034 to +0.0288 | +0.0020 |
| cosine vs shuffled | -0.0165 | -0.0716 to +0.0389 | -0.0797 |
| margin vs shuffled | -0.0010 | -0.0107 to +0.0093 | -0.0122 |

Aligned V23 cleared 1 of the four diagnostic comparisons. The planned feature-transfer criterion required all four.

[Pair-level margins and updates](run/probe/cpu_margins.json) · [Diagnostic analysis](run/probe/cpu_margins_report.json)

## Run receipts

| Shard | GPU | Started UTC | Finished UTC | Decode seconds | Frozen replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | NVIDIA GeForce RTX 3090 | 2026-12-16T07:11:39.539132+00:00 | 2026-12-16T08:18:28.099741+00:00 | 3925.51 | True |
| 1 | NVIDIA GeForce RTX 3090 | 2026-12-16T07:11:39.549335+00:00 | 2026-12-16T08:16:57.950517+00:00 | 3833.21 | True |

Each worker verifies the registered checkpoint files and adapter digests, runs all hooks on a development question, then repeats frozen generation after hook removal. The audit verifies all question identities and prompt lengths across matched arms. It requires completed jobs and one record per attempted answer.

Both RTX 3090 runs completed. The activation probe used the CPU because the available RTX 3060 remained occupied.
