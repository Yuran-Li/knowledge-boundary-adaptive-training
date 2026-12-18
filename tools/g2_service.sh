#!/usr/bin/env bash
# Explicit operator action only. Never schedule a second arm or restart on an unknown error.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source configs/paths.local.env
[[ $# == 2 && $1 =~ ^g2-aux-[[:alnum:]_-]{1,68}$ ]] || exit 2
run="${KBAT_RUNS:?}/$1"
unit="kbat-$1.service"
[[ -f "$run/outputs/protocol.json" && -f "$run/run.json" ]]
case "$2" in
  start)
    [[ ! -e "$run/PAUSE" && ! -e "$run/outputs/completion.json" ]]
    [[ ! -v CUDA_VISIBLE_DEVICES || $CUDA_VISIBLE_DEVICES == 0,1,2,3,4,5,6,7 ]] || exit 2
    bash tools/g2.sh "$1" check
    exec systemd-run --user --collect --unit="$unit" --working-directory="$PWD" \
      --property=KillMode=control-group --property=Restart=no --property=TimeoutStopSec=120s \
      --setenv=PATH="$PATH" /bin/bash "$PWD/tools/g2.sh" "$1" full 0,1,2,3,4,5,6,7
    ;;
  status)
    systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p Result || true
    for path in "$run/PAUSE" "$run/outputs/status.json" "$run/outputs/completion.json"; do
      if [[ -f "$path" ]]; then printf '%s\n' "$path"; cat "$path"; printf '\n'; fi
    done
    if [[ -f "$run/outputs/logs/formal.log" ]]; then tail -n 6 "$run/outputs/logs/formal.log"; fi
    ;;
  stop)
    touch "$run/PAUSE"
    if systemctl --user is-active --quiet "$unit"; then systemctl --user stop "$unit"; fi
    ;;
  *) exit 2 ;;
esac
