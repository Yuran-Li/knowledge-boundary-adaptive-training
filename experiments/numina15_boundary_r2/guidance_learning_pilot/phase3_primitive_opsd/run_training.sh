#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>train.lock
flock -n 9
[[ $# == 2 && "$1" =~ ^[0-7]$ && "$2" =~ ^[0-7]$ && "$1" != "$2" ]]
export HF_HOME=${HF_HOME} HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=${KBAT_PYTHON}
"$py" -B prepare.py
for mode in smoke formal; do
  if [[ "$mode" == smoke && -f smoke/primitive_opsd/passed.json ]]; then continue; fi
  if [[ "$mode" == formal ]]; then "$py" -B preflight.py; fi
  for g in "$@"; do
    busy=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$busy" ]] || { echo "GPU $g occupied"; exit 1; }
  done
  CUDA_VISIBLE_DEVICES=$1 ROLLOUT_GPU=$2 "$py" -Bu train.py primitive_opsd "$mode" >>"logs/train-$mode.log" 2>&1
  if [[ "$mode" == smoke ]]; then sleep 5; fi
done
