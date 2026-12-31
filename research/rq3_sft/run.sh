#!/usr/bin/env bash
# Call once per allocated arm in a managed session. No scheduler or auto-resume.
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd -P)
case "${1:-}" in
  inspect) mode=inspect ;;
  SFT|ALS-SFT) mode=train ;;
  *) echo "Usage: bash run.sh inspect | ARM DEVICE_IDS [--resume]" >&2; exit 2 ;;
esac
PY=${PY:?set the locked Python interpreter}
DATA=${DATA:?set the original Zero data directory}
MODEL=${MODEL:?set the pinned B0 snapshot}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
if [[ $mode == inspect ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec "$PY" -IB "$HERE/train.py" inspect --model "$MODEL" --data "$DATA"
fi
[[ $# == 2 || ( $# == 3 && $3 == --resume ) ]]
[[ $2 =~ ^[0-9]+(,[0-9]+)?$ ]]
IFS=, read -r -a ids <<< "$2"
if [[ ${#ids[@]} == 2 ]]; then [[ ${ids[0]} != "${ids[1]}" ]]; fi
: "${KBAT_SFT_COMMIT:?}" "${KBAT_SFT_PIN:?}" "${KBAT_DEVICE_LOCKS:?}" "${RUNS:?}"
[[ $RUNS == /* && -d $KBAT_DEVICE_LOCKS ]]
job="$RUNS/$1"
mkdir -p "$job/tmp" "$job/cache" "$job/logs"
export TMPDIR="$job/tmp" TMP="$job/tmp" TEMP="$job/tmp" XDG_CACHE_HOME="$job/cache"
export TORCH_HOME="$job/cache/torch" CUDA_CACHE_PATH="$job/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$job/cache/inductor" TRITON_CACHE_DIR="$job/cache/triton"
export CUDA_VISIBLE_DEVICES="$2"
exec "$PY" -IBu "$HERE/train.py" train --data "$DATA" --model "$MODEL" \
  --arm "$1" --num-gpus "${#ids[@]}" --job-root "$job" --commit "$KBAT_SFT_COMMIT" \
  --authorize SFT_TRAIN_92 "${@:3}" >> "$job/logs/train.log" 2>&1
