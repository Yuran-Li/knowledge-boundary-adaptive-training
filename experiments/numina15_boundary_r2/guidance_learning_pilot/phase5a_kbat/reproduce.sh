#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/cache/mpl"
py=${KBAT_PYTHON}
"$py" -B analysis5.py
"$py" -B report5.py
"$py" -B verify5.py
