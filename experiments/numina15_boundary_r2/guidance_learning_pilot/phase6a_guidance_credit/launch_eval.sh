#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
export VLLM_WORKER_MULTIPROC_METHOD=fork HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${KBAT_PYTHON}
"$py" -Bu evaluation5.py grade >>logs/grading.log 2>&1 &
grader=$!
trap 'kill "$grader" 2>/dev/null || true' EXIT
"$py" -Bu evaluation5.py manage >>logs/eval-manager.log 2>&1
wait "$grader"
trap - EXIT
