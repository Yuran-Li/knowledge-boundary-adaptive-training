#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=${KBAT_PYTHON}
"$py" -Bu grade.py >logs/grading.log 2>&1 &
grader=$!
trap 'kill "$grader" 2>/dev/null || true' EXIT
"$py" -Bu run_eval.py "$@"
wait "$grader"
trap - EXIT
"$py" -Bu analysis.py
