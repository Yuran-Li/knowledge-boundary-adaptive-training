#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl"
py=${KBAT_PYTHON}
"$py" -Bu prepare.py
if [[ "${1:-}" == prepare ]]; then exit 0; fi
"$py" -Bu analysis.py
"$py" -Bu controls.py
"$py" -Bu supplement.py
"$py" -Bu figures.py
echo "Local report with embedded findings excluded. Stopped after analysis." >&2
exit 2
