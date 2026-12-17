#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gpu=${1:?Supply the index of an assigned idle GPU}
[[ "$gpu" =~ ^[0-9]+$ ]]
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python_bin=${KBAT_PYTHON}
[[ -f freeze.json ]]
"$python_bin" -B validate_cpu.py
processes=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$processes" ]]; then
  echo "GPU $gpu is occupied." >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
"$python_bin" -Bu rollout.py
"$python_bin" -Bu reliance.py
CUDA_VISIBLE_DEVICES='' "$python_bin" -Bu analysis.py
