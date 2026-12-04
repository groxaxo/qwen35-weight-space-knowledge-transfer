# Qwen3.5-9B V20 reasoning adapter

December 5, 2026

## Executive summary

V20 solved **224 of 384 held-out problems (58.3%)** after training on solver-verified intermediate steps and final answers. The answer-only adapter solved **89 (23.2%)** and frozen Qwen3.5-9B solved **82 (21.4%)**. V20 gained **35.2 percentage points** over the matched control, with a paired 95% bootstrap interval of **31.0 to 39.6**. [Paired results and per-family counts](run/summary.json)

The gain was strongest on math and standard reasoning. On the harder reasoning subset, V20 solved **6/96** compared with **8/96** for frozen 9B. After detaching V20, the existing coding route reproduced all 100 archived verdicts and the ordinary route reproduced all 84 archived responses and its saved perplexity. [Preservation receipt](run/preservation.json)

## Results by split and problem family

| Model | Standard holdout | Harder-structure holdout | Combined (standard + harder) |
| --- | ---: | ---: | ---: |
| Frozen Qwen3.5-9B | 69/192 | 13/192 | 82/384 (21.4%) |
| Answer-only adapter | 64/192 | 25/192 | 89/384 (23.2%) |
| **V20** | **160/192** | **64/192** | **224/384 (58.3%)** |

| Problem family across both holdouts | Frozen 9B | Answer-only | V20 |
| --- | ---: | ---: | ---: |
| Fractions | 16/96 | 3/96 | **78/96** |
| Linear systems | 47/96 | 63/96 | **71/96** |
| Capped transfers | 9/96 | 7/96 | **51/96** |
| Scheduling | 10/96 | 16/96 | **24/96** |

V20 solved 149/192 math problems and 75/192 reasoning problems. The harder split increased fraction terms, introduced non-integer system solutions, increased transfer steps and accounts, and grew dependency graphs. V20 passed 58/96 harder math problems versus 5/96 for frozen 9B. The corresponding harder reasoning scores were 6/96 and 8/96. [Frozen datasets](curriculum/manifest.json) · [Per-task results](run/solver_steps/structural_holdout_compact.json)

## What the gain measures

Each arm received the same compact-step prompt and a 384-token generation cap. V20, answer-only, and frozen 9B respectively returned 245, 241, and 84 parseable answers. They reached the cap on 141, 144, and 296 problems. On the 175 prompts where V20 and answer-only both returned parseable answers, V20 solved 163 and the control solved 75. On the 74 where V20 and frozen 9B both returned a parseable answer, they solved 71 and 72. These subsets describe completion under the chosen settings and selection by both models' behavior. Much of the gap against frozen 9B came from finishing within the budget. [Completion analysis](run/summary.json)

The compact prompt elicited prose. No generation passed the structured intermediate-step certificate checker under that prompt. The accuracy reported here measures exact final answers. It covers four generated problem families and one fit per training condition. The paired bootstrap resamples task differences within each family and holdout split. It captures variation over tasks under this setup. [Evaluator and certificate grading](v20/evaluate_v20.py)

## Training and evaluation

Both adapters trained on the same 512 generated problems, with the same prompts, initial parameters, per-epoch order and optimizer settings. The answer-only control received final answers. V20 received solver-checked intermediate states and final answers. The solver implements exact rational arithmetic, capped transfers and critical-path scheduling. Its verifier checks each intermediate state against the problem instance. [Curriculum generator](verified_curriculum.py) · [Supervision builder](build_supervision.py) · [Frozen supervision](supervision/manifest.json)

The base was frozen BF16 Qwen3.5-9B. Each adapter has 64 bottleneck channels at MLP layers 15, 19, 20 and 29, with 2,097,152 FP32 parameters and an 8% residual RMS cap. Training ran for two epochs and 512 optimizer updates at learning rate 0.00065 and weight decay 0.01. The loss is cross-entropy averaged per example plus 3× KL against the archived V5 anchors. Per epoch, V20 supervised 13,412 tokens and the control supervised 4,081 tokens. [Pinned base revision](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) · [V20 configuration](run/solver_steps/train_config.json) · [Training receipt](run/solver_steps/train_receipt.json) · [Control receipt](run/answer_only/train_receipt.json)

Frozen 9B selected the compact-step prompt on 96 development problems, scoring 31/96 versus 2/96 with the training-matched prompt. All arms then used the selected prompt, greedy decoding, batch size 16 and a fixed 384-token budget over 192 standard and 192 harder problems. Final-answer grading checks numeric equivalence with exact rationals. [Development selection](run/evaluation_config.json) · [Archived raw generations](run/solver_steps/holdout_compact.json)

## Reproduce

Training used PyTorch 2.13.0+cu130 and Transformers 5.5.3 on RTX 3090s. Run from the Git repository root or from the root of the Hugging Face reproduction archive. Use a CUDA PyTorch installation and the previous study's pinned Python dependencies. The archived coding replay uses the prior adapter and requires Docker and the pinned sandbox image. [Python dependencies](../qwen35-9b-adapter-study/requirements.txt) · [Coding replay environment](../qwen35-9b-adapter-study/README.md#reproduce-the-release)

```bash
study="$PWD/experiments/qwen35-9b-v20"
model="$PWD/models/qwen35-9b"
run="$PWD/v20-replay"

hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "$model" --exclude '.git*'
python -m pip install -r experiments/qwen35-9b-adapter-study/requirements.txt

# Audit the archived figures on CPU without generating new model responses.
python "$study/v20/verify_release.py"
python "$study/v20/summarize_v20.py" "$study/run" --verify

# Refit both adapters and rerun development, holdouts, and preservation.
python "$study/v20/train.py" solver_steps --model "$model" --run "$run"
python "$study/v20/train.py" answer_only --model "$model" --run "$run"
docker pull python@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
bash "$study/v20/run_final.sh" "$(command -v python)" "$model" "$run"
```

To replay the actual trained checkpoints, use the two safetensors files on Hugging Face instead of running the fit commands. Copy each archived "train_receipt.json" alongside its corresponding weights so the evaluation can verify the file hash.

```bash
release=groxaxo/Qwen3.5-9B-V20-Reasoning-Adapter
for arm in solver_steps answer_only; do
  mkdir -p "$run/$arm"
  hf download "$release" "v20_$arm.safetensors" --local-dir "$run/$arm"
  cp "$study/run/$arm/train_receipt.json" "$run/$arm/"
done
bash "$study/v20/run_final.sh" "$(command -v python)" "$model" "$run"
python "$study/v20/infer_v20.py" 'Find the exact value of (1/3 + 1/4) × 2.' --model "$model" --run "$run"
```

The release weights provide the learned FP32 residual adapter for the pinned model. The loader supplies the adapter hooks and verifies the saved hash. Refit runs can vary by hardware, kernels and library versions. [Weights, model card and source archive](https://huggingface.co/groxaxo/Qwen3.5-9B-V20-Reasoning-Adapter)

The preservation replay uses the earlier coding and V5 evidence with its existing attribution. [Previous study data and licensing](../qwen35-9b-adapter-study/DATA_LICENSE.md) · [Source code license](../../LICENSE)
