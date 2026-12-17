#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
if [[ ! -f freeze_v2.json && -z "${TEACHER_API_KEY:-}${OPENAI_API_KEY:-}" ]]; then
    read -rsp 'Teacher API key: ' TEACHER_API_KEY
    echo
    export TEACHER_API_KEY
fi
exec "${KBAT_PYTHON}" -Bu extension.py
