#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd -P)
source "${KBAT_PATHS:-$src/../../../../configs/paths.local.env}"
unset PYTHONPATH PYTHONHOME
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
dest="${1:-$KBAT_RUNS/phase6b-mechanism-$(date +%Y%m%d-%H%M%S)}"
[[ "$(dirname "$dest")" == "$KBAT_RUNS" && "$(basename "$dest")" == phase6b-mechanism-* ]] || exit 2
mkdir -m 700 "$dest"
MPLCONFIGDIR=$(mktemp -d)
export MPLCONFIGDIR
trap 'rm -f "$MPLCONFIGDIR"/fontlist-*.json && rmdir "$MPLCONFIGDIR"' EXIT
for script in diagnose figures report; do
  "$KBAT_PYTHON" -B "$src/$script.py" "$dest"
done
mkdir "$dest/code"
cp "$src"/*.py "$src"/*.md "$src/reproduce.sh" "$dest/code/"
"$KBAT_PYTHON" -B "$src/check.py" "$dest"
printf '%s\n' "$dest"
