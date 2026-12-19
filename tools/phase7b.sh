#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source "${KBAT_LOCAL_ENV:-configs/paths.local.env}"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export KBAT_ROOT="$PWD" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
dir=experiments/numina15_boundary_r2/guidance_learning_pilot/phase7b_truncation
case "$1" in
  prepare|test|run|status|score|analyze|report) script=$1; shift;;
  *) exit 2;;
esac
exec "$KBAT_PYTHON" -u "$dir/$script.py" "$@"
