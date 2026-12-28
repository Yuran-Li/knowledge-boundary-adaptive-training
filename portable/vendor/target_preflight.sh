#!/usr/bin/env bash
# Read-only target preflight. Explicit target mode is mandatory before any NVML query.
set -Eeuo pipefail
trap 'echo "FAIL preflight line $LINENO" >&2' ERR
[[ $# == 2 && ( "$2" == --target || "$2" == --cpu-only ) ]] || { echo 'Usage: target_preflight.sh EXISTING_ROOT --target|--cpu-only' >&2; exit 2; }
root=$(realpath -e -- "$1")
exec 8<"$root"
flock -n 8 || { echo 'Target busy' >&2; exit 2; }
[[ -x /usr/bin/python3 ]] || { echo 'BLOCKED need system Python 3' >&2; exit 3; }
exec /usr/bin/python3 -IB "$(cd -- "$(dirname -- "$0")" && pwd -P)/preflight.py" "$root" "$2"
