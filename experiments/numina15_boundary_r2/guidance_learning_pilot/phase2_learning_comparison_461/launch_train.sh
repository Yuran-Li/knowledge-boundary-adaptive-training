#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME}
py=${KBAT_PYTHON}
for g in "$@"; do [[ "$g" =~ ^[0-7]$ ]]; done
[[ "$#" == 5 ]]
[[ "$(printf '%s\n' "$@"|sort -u|wc -l)" == 5 ]]
free() {
  for g in "$@"; do
    p=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$p" ]] || { echo "GPU $g occupied"; return 1; }
  done
}
mkdir -p logs
exec 9>training.lock
flock -n 9
for mode in smoke formal; do
  if [[ "$mode" == formal ]]; then
    "$py" -B verify_smoke.py
    "$py" -B check_evidence.py
  fi
  free "$@"
  CUDA_VISIBLE_DEVICES=$1 ROLLOUT_GPU=$2 "$py" -Bu train.py relation_opsd "$mode" >>"logs/relation-$mode.log" 2>&1 & a=$!
  CUDA_VISIBLE_DEVICES=$3 ROLLOUT_GPU=$4 "$py" -Bu train.py full_solution_opsd "$mode" >>"logs/solution-$mode.log" 2>&1 & b=$!
  CUDA_VISIBLE_DEVICES=$5 "$py" -Bu train.py full_solution_sft "$mode" >>"logs/sft-$mode.log" 2>&1 & c=$!
  failed=0
  for p in "$a" "$b" "$c"; do wait "$p" || failed=1; done
  [[ "$failed" == 0 ]]
  if [[ "$mode" == smoke ]]; then "$py" -B verify_smoke.py; fi
done
