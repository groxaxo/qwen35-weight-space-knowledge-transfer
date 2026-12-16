# V28 paired activation test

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
