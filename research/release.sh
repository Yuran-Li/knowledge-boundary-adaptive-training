#!/bin/bash
set -euo pipefail
umask 077
bundle=$(realpath -e "${1:?assembled bundle}")
src=$(cd "$(dirname "$0")/.." && pwd -P)
rev=$(git -C "$src" rev-parse HEAD)
cd "$bundle"
[[ ! -e REVISION && ! -e SHA256SUMS && ! -L REVISION && ! -L SHA256SUMS ]]
echo "84cfad3d59632de448cdda9a866201bdf7fce482c5a9059f789a878fe5c564bb  stage1/SHA256SUMS" | sha256sum -c -
"$src/kbatctl" snapshot --dest "$bundle/code/$rev"
test "$(git -C "code/$rev" rev-parse HEAD)" = "$rev"
find "code/$rev" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$rev.sha256"
sha256sum -c --quiet "$rev.sha256"
sha256sum "$rev.sha256"
# One immutable publication per directory. Use a new bundle for another release.
set -o noclobber
printf '%s\n' "$rev" > REVISION
{
  sha256sum REVISION "$rev.sha256" stage1/SHA256SUMS
  cat "$rev.sha256"
  awk '{print $1 "  stage1/" $2}' stage1/SHA256SUMS
} > SHA256SUMS
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS
