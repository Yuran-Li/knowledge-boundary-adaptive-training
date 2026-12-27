#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && $1 == --cpu ]] || { echo 'Usage: bash scripts/verify_train_eval.sh --cpu' >&2; exit 2; }
umask 077
unset PYTHONPATH PYTHONHOME
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -IB scripts/kbat.py verify --cpu
