#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source configs/paths.local.env
[[ $# == 3 && $1 =~ ^g2-cal-[a-zA-Z0-9_-]+$ && $2 =~ ^(prepare|calibrate)$ && $3 =~ ^[0-7]$ ]]
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export KBAT_ROOT="$KBAT_RUNS/$1/workspace"
export KBAT_RUN_DIR="$KBAT_ROOT" CUDA_VISIBLE_DEVICES="$3" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=fork
if [[ $2 == prepare ]]; then export CUDA_VISIBLE_DEVICES=''; fi
cd "$KBAT_RUN_DIR"
exec "$KBAT_PYTHON" -Bu experiments/numina15_boundary_r2/guidance_learning_pilot/phase7a_auxiliary/calibrate.py "$2"
