#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/kbat-audit-mpl"
py=${KBAT_PYTHON}
cure=${KBAT_CURE_PYTHON}
nice -n 10 "$cure" -B serialization.py
nice -n 10 "$py" -B implementation.py
nice -n 10 "$py" -B losses.py
nice -n 10 "$py" -B trajectories.py
nice -n 10 "$py" -B analyze.py
nice -n 10 "$py" -B training_behavior.py
nice -n 10 "$cure" -B supplemental.py
nice -n 15 "$py" -B endpoints.py
nice -n 10 "$py" -B projections.py
nice -n 10 "$py" -B figures.py
echo "Local report with embedded findings excluded. Stopped after analysis." >&2
exit 2
