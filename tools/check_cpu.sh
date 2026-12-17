#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=${1:-configs/paths.local.env}
[[ -f "$cfg" ]] || { echo 'Supply a trusted local path configuration' >&2; exit 2; }
# shellcheck disable=SC1090
source "$cfg"
unset PYTHONPATH PYTHONHOME KBAT_RUN_DIR
export KBAT_ROOT="$PWD" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${KBAT_PYTHON:?}" -IB tools/selfcheck.py
