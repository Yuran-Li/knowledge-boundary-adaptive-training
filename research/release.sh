#!/bin/bash
set -euo pipefail
umask 077
bundle=$(realpath -e "${1:?assembled bundle}")
src=$(cd "$(dirname "$0")/.." && pwd -P)
rev=$(git -C "$src" rev-parse HEAD)
cd "$bundle"
echo "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c  stage1/SHA256SUMS" | sha256sum -c -
"$src/kbatctl" snapshot --dest "$bundle/code/$rev"
test "$(git -C "code/$rev" rev-parse HEAD)" = "$rev"
find "code/$rev" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$rev.sha256"
sha256sum -c --quiet "$rev.sha256"
sha256sum "$rev.sha256"
