#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
py=${KBAT_PYTHON}
"$py" -Bu evaluate4b.py grade >>logs/grading.log 2>&1 &
grading_pid=$!
"$py" -Bu supervise_eval.py 4 5 6 7 0 1 2 3 >>logs/evaluation-driver.log 2>&1 &
eval_pid=$!
"$py" -Bu train4b.py 0 1 2 3 >>logs/training-driver.log 2>&1
wait "$eval_pid"
wait "$grading_pid"
"$py" -B audit_weights.py
bash reproduce.sh >>logs/analysis.log 2>&1
