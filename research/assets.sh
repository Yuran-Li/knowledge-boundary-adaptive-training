#!/bin/bash
# Assemble immutable layers separately so code-only upgrades never touch the kit.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
runtime=$(realpath -e "${3:?verified v1 runtime/env}")
src=$(realpath -e "${1:?Stage 1 deploy directory}")
dest=${2:?new bundle directory}
[[ "$dest" == /* && ! -e "$dest" && ! -L "$dest" ]]
echo "61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c  $src/SHA256SUMS" | sha256sum -c -
mkdir "$dest"
mkdir "$dest/stage1"
cd "$src"
cp SHA256SUMS "$dest/stage1/"
while read -r hash name; do
  [[ -f "$name" && ! -L "$name" ]]
  cp --parents --reflink=auto "$name" "$dest/stage1/"
done <SHA256SUMS
cd "$dest/stage1"
sha256sum --quiet -c SHA256SUMS
touch "$dest/.new-v2-assembly"
/usr/bin/python3 -IB "$here/project_kit.py" "$(dirname "$src")" "$dest" "$runtime"
sha256sum --quiet -c SHA256SUMS
/usr/bin/python3 -IB "$here/ada_kit.py" "$dest/stage1"
echo "b515d2d6e25c99af3120e7e1774e67ec3c7245adc14b5dc7669ce6ec47241f60  SHA256SUMS" | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
echo ASSETS_OK
