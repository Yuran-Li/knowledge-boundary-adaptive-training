#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HOME=${HF_HOME} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=${KBAT_PYTHON}
case "${1:-analysis}" in
prepare) "$py" -B prepare.py && "$py" -B test_cpu.py ;;
run) mkdir -p receipts; exec "$py" -Bu replay_queue.py >>queue.log 2>&1 ;;
analysis) "$py" -B analyze.py && "$py" -B verify_results.py ;;
*) exit 2 ;;
esac
