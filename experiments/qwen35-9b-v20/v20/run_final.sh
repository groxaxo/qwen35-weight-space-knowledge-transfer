#!/usr/bin/env bash
set -euo pipefail

v20_python=$1
model=$2
run=$3
study_dir=$(dirname -- "$0")
"$v20_python" -B "$study_dir/evaluate_v20.py" frozen_9b answer_only solver_steps --replay-routes --model "$model" --run "$run"
"$v20_python" -B "$study_dir/summarize_v20.py" "$run"
