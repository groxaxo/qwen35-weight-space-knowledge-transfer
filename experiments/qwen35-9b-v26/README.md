# Qwen3.5-9B V26 calculator-assisted reasoning

V26 evaluates the pinned **V21 adapter with an exact calculator** as a public experimental candidate. It scored **80/200** on the hard pilot, compared with **60/200** for direct V21 and **72/200** for direct frozen Qwen3.5-9B. The difference against frozen 9B was **+4.0 percentage points**, with a paired 95% interval of **−4.0 to +12.0**. The independent promotion check scored 74/200 for the candidate and 73/200 for frozen 9B with the certificate prompt. The +0.5-point difference missed the five-point gate and its paired interval crossed zero. V26 remains an experimental candidate. [Independent test](CONFIRMATION.md) [Detailed results](RESULTS.md) · [Promotion record](promotion.json)

| Model | Direct | Calculator available | Calculator result withheld |
| --- | ---: | ---: | ---: |
| Frozen Qwen3.5-9B | 72/200 | 67/200 | 55/200 |
| V21 | 60/200 | **80/200** | 58/200 |

Both models answered the same 200 synthetically generated problems across scheduling, capped transfers, rational arithmetic, and linear systems. Each attempt shared **2,048 generated tokens** across the initial response and any follow-up. The available and withheld conditions reuse the same initial generation and calculator request. The calculator executes only arguments emitted by the model. The frozen case structure and answer key are used by the offline grader. [Raw scorecard](evidence/summary.json) · [Token and calculator audit](evidence/audit.json)

On V21, supplying the result improved accuracy by **11 points** over withholding it. V21 emitted 30 valid calls. It had enough tokens left to receive a result in 27 cases and gave a correct final answer in 23 of those. The released behavior uses the existing V21 weights and a calculator at inference time. [Raw V21 generations](evidence/v21.calculation.json)

## Verify the archived study

Use Python 3.12 or newer. The CPU verifier rebuilds the seeded problem list, replays the calculator and exact-answer grading on the archived generations, checks the per-attempt budgets, and recomputes the paired results. Run from the repository root.

```bash
study="$PWD/experiments/qwen35-9b-v26"
python -m pip install -r "$study/requirements-cpu.txt"
python "$study/verify_release.py"
```

## Run the candidate configuration

The shipped runner uses eager vLLM BF16 on a CUDA GPU. The recorded environment used an RTX 3090, vLLM `0.1.dev26393+gf247de72b`, PyTorch `2.14.0+cu132`, Transformers `5.24.1`, and Safetensors `0.8.0`. A compatible vLLM build needs Qwen3.5 support and the paged worker extension interface. Model files resolve to pinned Hugging Face revisions. The runner SHA-checks the V21 adapter. Use `V26_MODEL_DIR` and `V26_V21_WEIGHTS` for local copies. The local base is checked against the archived configuration and weight-index digests. [Base model revision](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [V21 adapter revision](https://huggingface.co/groxaxo/Qwen3.5-9B-V21-Reasoning-Adapter/tree/a02800aa49f5798f73d7be970fb4ec4e6ff59cb0)

```bash
study="$PWD/experiments/qwen35-9b-v26"
export PYTHONPATH="$study${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4
python "$study/infer.py" 'Solve 2x + 3y = 9 and 7x - y = 4. Find 4x - y exactly.' --json
```

For a fresh six-condition replay, run `python "$study/pilot.py" evaluate` in the same environment. It saves generated data to `run/` under the experiment directory and supports restart by batch. The archived `evidence/` directory contains the original evaluated generations. Its input receipts preserve the hashes of the original local scripts. This checkout supplies portable model loading and retains the same generation, extraction and grading settings. [Evidence checksums](evidence_manifest.json) · [Source license](../../LICENSE)
