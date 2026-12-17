#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>run.lock
flock -n 9
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${KBAT_PYTHON}
(( $# > 0 ))
devices=("$@")
declare -A seen
for gpu in "${devices[@]}"; do
  [[ "$gpu" =~ ^[0-7]$ && -z "${seen[$gpu]:-}" ]]
  seen[$gpu]=1
done
workers() {
  local stage=$1
  local pids=() failed=0
  for gpu in "${devices[@]}"; do
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$busy" ]] || { echo "GPU $gpu is busy"; return 1; }
  done
  for rank in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES=${devices[$rank]} "$py" -Bu phase1c.py "$stage" "$rank" "${#devices[@]}" >>"logs/$stage-$rank.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}
workers generate
"$py" -Bu phase1c.py grade
workers score
"$py" -Bu analyze.py
