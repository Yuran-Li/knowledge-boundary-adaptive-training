#!/bin/bash
set -euo pipefail
umask 077
bundle=$(realpath -e "${1:?bundle root}")
target=${2:?new target}
rev=$(git -C "$(dirname "$(realpath "$0")")" rev-parse HEAD)
cd "$bundle"
sha256sum -c --quiet "$rev.sha256"
echo "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c  stage1/SHA256SUMS" | sha256sum -c -
(cd stage1 && sha256sum -c --quiet SHA256SUMS)
bash stage1/kit/restore.sh "$target"
export KBAT_PYTHON="$target/runtime/env/bin/python"
"code/$rev/kbatctl" cpu --platform vast --root "$target" --kit "$bundle/stage1"
