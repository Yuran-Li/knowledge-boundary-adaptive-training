#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${KBAT_PYTHON}
"$py" -B data.py
"$py" -B semantic.py
if [[ $(find cache/forward -maxdepth 1 -name '*.done' 2>/dev/null | wc -l) != 58 ]]; then
    "$py" -B cpu_first.py
    "$py" -B forward.py 0 1 2 3 4 5 6 7
fi
"$py" -B analyze.py
"$py" -B report.py
"$py" -B verify.py
