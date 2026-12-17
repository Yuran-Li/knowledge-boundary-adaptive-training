#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME} PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
exec "${KBAT_PYTHON}" -Bu supervise_eval.py "$@"
