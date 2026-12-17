#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -f freeze.json && -z "${TEACHER_API_KEY:-}${OPENAI_API_KEY:-}" ]]; then
  read -rsp 'Teacher API key: ' TEACHER_API_KEY
  echo
  export TEACHER_API_KEY
fi
"${KBAT_PYTHON}" -B generate_guidance.py
"${KBAT_PYTHON}" -B validate_cpu.py
