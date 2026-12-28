#!/bin/bash
set -euo pipefail
umask 077
export HOME=/nonexistent GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_OPTIONAL_LOCKS=0
export XDG_CONFIG_HOME=/nonexistent CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
unset KBAT_DATA_ROOT KBAT_RUNTIME HF_HOME HF_TOKEN HUGGING_FACE_HUB_TOKEN TRANSFORMERS_CACHE XDG_CACHE_HOME PYTHONPATH PYTHONHOME GIT_DIR GIT_INDEX_FILE GIT_WORK_TREE
export PATH=/usr/bin:/bin:/usr/local/bin
bundle=$(realpath -e "${1:?bundle root}")
target=${2:?new target}
rev=$(git -C "$(dirname "$(realpath "$0")")" rev-parse HEAD)
cd "$bundle"
test "$(cat REVISION)" = "$rev"
sha256sum -c --quiet SHA256SUMS
sha256sum -c --quiet "$rev.sha256"
echo "36f04434afb899e2499cc131349d14ac70935bb015faa9289ea33bda25d1d0c3  stage1/SHA256SUMS" | sha256sum -c -
(cd stage1 && sha256sum -c --quiet SHA256SUMS)
bash stage1/kit/restore.sh "$target"
export TMPDIR="$target/tmp" HOME="$target/home"
export KBAT_PYTHON="$target/runtime/env/bin/python"
"code/$rev/kbatctl" cpu --platform vast --root "$target" --kit "$bundle/stage1"
