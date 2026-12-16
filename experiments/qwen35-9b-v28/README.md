# V28 · Qwen3.5-9B reasoning and activation transfer

V28 tested how often frozen Qwen3.5-9B and the earlier V21 and V23 adapters could solve reasoning problems without tools. Each of 440 questions received ten generations at a **2,048-token cap per attempt**. The two panels were scored separately.

| System | 240 fresh questions | 200 BIG-Bench Hard questions |
| --- | ---: | ---: |
| Frozen 9B, standard prompt | 126/240 (52.5%) | 172/200 (86.0%) |
| Frozen 9B, structured prompt | 141/240 (58.8%) | 173/200 (86.5%) |
| Frozen 9B, standard prompt with voting | 151/240 (62.9%) | 175/200 (87.5%) |
| Frozen 9B, structured prompt with voting | **166/240 (69.2%)** | **175/200 (87.5%)** |
| V21 | 124/240 (51.7%) | 170/200 (85.0%) |
| V23 aligned features | 138/240 (57.5%) | 167/200 (83.5%) |
| V23 traces only | 124/240 (51.7%) | 167/200 (83.5%) |
| V23 shuffled features | 126/240 (52.5%) | 167/200 (83.5%) |

A greedy generation and two sampled generations improved accuracy by **10.4 percentage points on the fresh panel** under each prompt. The structured vote fixed 27 errors and lost two correct answers. Its paired 95% interval was **+6.7 to +14.6 points**, with a Holm-adjusted *p* of **0.0000065** across the eight fresh comparisons. Five of six fresh families gained answers. Individual family comparisons are descriptive. Neither vote cleared the preregistered replication rule on the public panel. [Full results](RESULTS.md)

V23 aligned finished below frozen 9B with the same prompt on both panels. Its five-point fresh lead over shuffled features missed the corrected threshold, and the two arms tied on BIG-Bench Hard. An exploratory replay of 64 earlier math pairs also failed to find an activation or answer-margin advantage over the shuffled control. V28 trained no new weights. [Activation results](PROBE.md)

## Read and inspect the study

| Resource | Contents |
| --- | --- |
| [Methods](METHODS.md) | Questions, prompts, statistical decisions, controls and limitations |
| [Results](RESULTS.md) | Counts by family, paired wins and losses, intervals, adjusted p-values, caps and token use |
| [Frozen protocol](run/protocol.json) | Pre-run timestamp, checkpoint and source hashes, exact inference parameters and decision rules |
| [Question set](run/questions.json) and [answer key](run/key.json) | 240 fresh questions and 200 sampled public questions, joined by question hash |
| [Raw generations](run/raw/) and [raw-run audit](run/audit.json) | All 4,400 answers, generation lengths, seeds, batch order, hook state and completion checks |
| [Question-level outcomes](run/scored.json) and [paired statistics](run/results.json) | All arm scores, normalized answers, test statistics and gates in JSON |
| [Voting replay](run/consensus.json) | First-parseable comparison and the cost of skipping a third call when the vote is already determined |
| [Probe evidence](run/probe/) | Tokenized probe inputs, projected targets, pairwise residuals and archived and replayed margins |
| [Checksums](SHA256SUMS) and [model fixtures](checkpoints/) | Integrity manifest and exact V21/V23 adapters used for replay |

The inference source is in [generate.py](generate.py) and the [worker hook](reference/math_student_worker.py). The [task generators](tasks.py), [answer parser](grade.py), [paired analysis](evaluate.py), [vote policy](consensus.py) and [report builder](report.py) are included.

## Reproduce the results on CPU

From this directory in a Python 3.12 environment, run

```sh
python -m pip install -r requirements-cpu.txt
python -B -m unittest test_v28
python -B verify_release.py
```

The verifier checks every released file against its recorded digest and reconstructs the 240 fresh inputs and keys. It regrades the saved text for all 4,400 attempts, recomputes the paired tests and confidence intervals, checks the voting costs, and recalculates the activation statistics from the archived tensors. It requires NumPy and the files in this directory. It runs without PyTorch, model access or a GPU.

To render the report again, run `python -B report.py` in a writable checkout. The main verification command reads the evidence without rewriting it. [Verification source](verify_release.py)

## Rerun model inference

Use the [official Qwen3.5-9B snapshot](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) and the four adapters shipped here. The approximately 19 GB base model comes from Hugging Face. The replay script stages the original directory structure, links the snapshot and checks the adapter digests.

```sh
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir /path/to/qwen35-9b
python -B stage_replay.py --model-dir /path/to/qwen35-9b --output /path/to/v28-replay
cd /path/to/v28-replay/v28

export PYTHONPATH="$PWD/reference"
export OMP_NUM_THREADS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1

python -B -u generate.py 0
python -B -u generate.py 1
python -B evaluate.py
```

Run the shards sequentially on one 24 GB card or concurrently on two independent cards. Submit workers through your GPU queue on shared systems. Each worker verifies the SHA-256 digest of every pinned base file before loading it. The original runtime was Python 3.12 with vLLM `0.1.dev26393+gf247de72b`, PyTorch `2.14.0+cu132`, Transformers `5.24.1`, NumPy `2.3.5` and Safetensors `0.8.0`. The study ships the inference source and receipts. Use a vLLM build with Qwen3.5 and the worker extension interface. A different kernel, vLLM build or batching schedule can change generated text. The CPU results replay is deterministic from the supplied evidence. [Runtime receipts](run/audit.json) · [Replay staging](stage_replay.py)

The supplemental diagnostic can also rerun in the staged workspace. It reads the original BF16 weights one layer at a time. In the staged `v28` directory with the packages above installed, run

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  python -B -u probe_worker.py 320d45d7bb3f78776e9a4295c5b3a9e6f818e0a7e322457c66612fcb52182c28 --cpu
python -B probe_score.py cpu_margins.json
```

For a CUDA probe, use the same command without `--cpu` or the empty `CUDA_VISIBLE_DEVICES`, through your GPU queue if applicable. It writes `run/probe/margins.json`. The V28 activation numbers came from the CPU replay.

## Provenance and licenses

The archived run protocol is unchanged. The public probe specification omits two host-specific execution paths. The raw CPU probe record retains the original specification and worker digests. The published worker reads the same tensor ranges from a local snapshot. The generation, parsing and statistical decisions for the 440 questions are unchanged. The prior V21 and three V23 adapter files are supplied solely as the exact configurations evaluated in V28.

The [BIG-Bench Hard sample](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh) is included with its [MIT license](reference/BBH-LICENSE). See the [repository’s Apache 2.0 license](../../LICENSE) for the study code.
