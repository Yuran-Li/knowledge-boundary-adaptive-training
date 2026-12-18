#!/usr/bin/env bash
# Only use GPU modes within an authorized allocation. Smoke needs four devices.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export G2_PATHS="$PWD/configs/paths.local.env"
source "$G2_PATHS"
[[ $# -ge 2 && $1 =~ ^[[:alnum:]][[:alnum:]_.-]{0,79}$ ]] || exit 2
[[ $1 == g2-aux-* ]] || exit 2
case "$2" in
  freeze|check|analysis) [[ $# == 2 ]] || exit 2 ;;
  smoke) [[ $# == 3 && $3 =~ ^[0-7](,[0-7]){3}$ ]] || exit 2
        [[ ! -v CUDA_VISIBLE_DEVICES || $CUDA_VISIBLE_DEVICES == "$3" ]] || exit 2 ;;
  full|train|eval) [[ $# == 3 && $3 =~ ^[0-7](,[0-7]){7}$ ]] || exit 2
        [[ ! -v CUDA_VISIBLE_DEVICES || $CUDA_VISIBLE_DEVICES == "$3" ]] || exit 2 ;;
  *) exit 2 ;;
esac
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export KBAT_ROOT="${KBAT_RUNS:?}/$1/workspace"
export KBAT_RUN_DIR="$KBAT_ROOT" CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$KBAT_RUN_DIR"
[[ "$(pwd -P)" == "$KBAT_RUN_DIR" && -f .git && -f ../run.json ]] || exit 2
exec "$KBAT_PYTHON" -Bu experiments/numina15_boundary_r2/guidance_learning_pilot/phase7a_auxiliary/driver_g2.py "${@:2}"
