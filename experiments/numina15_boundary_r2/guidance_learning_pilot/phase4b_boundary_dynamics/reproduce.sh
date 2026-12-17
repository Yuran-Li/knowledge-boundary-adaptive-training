#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/cache/matplotlib"
py=${KBAT_PYTHON}
case "${1:-analyze}" in
  analyze) "$py" -B analyze4b.py; "$py" -B report4b.py; "$py" -B verify4b.py ;;
  prepare) "$py" -B prepare.py ;;
  train) shift; "$py" -Bu train4b.py "$@" ;;
  evaluate) shift; "$py" -Bu supervise_eval.py "$@"; "$py" -Bu evaluate4b.py grade ;;
  *) exit 2 ;;
esac
