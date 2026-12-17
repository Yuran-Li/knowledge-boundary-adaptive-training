#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
export HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec "${KBAT_PYTHON}" -Bu run5.py "${1:-full}" >>logs/driver.log 2>&1
