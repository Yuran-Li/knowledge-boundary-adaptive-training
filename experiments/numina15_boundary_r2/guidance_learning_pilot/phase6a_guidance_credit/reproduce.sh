#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
[[ "$(cd ../../../.. && pwd -P)" == "${KBAT_RUN_DIR:?prepare an isolated run worktree first}" ]] || exit 2
mkdir -p logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=${HF_HOME} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
py=${KBAT_PYTHON}
case "${1:-full}" in
full) exec "$py" -Bu run5.py >>logs/driver.log 2>&1 ;;
cpu) export CUDA_VISIBLE_DEVICES=''; "$py" -Bu protocol.py; "$py" -Bu check6.py; "$py" -B -c "import runpy;runpy.run_path('tests/test_analysis.py',run_name='__main__')" ;;
analysis) export CUDA_VISIBLE_DEVICES=''; "$py" -Bu training_audit.py; "$py" -Bu analysis6.py ;;
status) tail -n 3 logs/driver.log; if test -f logs/eta.json; then cat logs/eta.json; echo; fi; if test -f logs/formal-D.log; then tail -n 3 logs/formal-D.log; fi
"$py" -B -c "import json,pathlib; fs=list(pathlib.Path('evaluation').glob('*/*/*.timing'));print('Evaluation',sum(json.load(open(f))['responses'] for f in fs),'/ 11784');print('Scored shards',sum(f.with_suffix('.grades').exists() for f in fs),'/ 150')" ;;
*) exit 2 ;;
esac
