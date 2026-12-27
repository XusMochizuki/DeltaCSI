#!/usr/bin/env bash
# Build csi_recv once and flash it to the explicitly selected receivers.
#   tools/flash_rx.sh 02:00:00:00:00:03
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/tools/devices.sh"

macs=("$@")
if (( $# == 0 )); then echo "usage: $0 RX_SERIAL [RX_SERIAL ...]" >&2; exit 2; fi
for mac in "$@"; do
    [[ "$mac" =~ ^([0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}$ && -e "$(dev_path "$mac")" ]] || { echo "Invalid RX: $mac" >&2; exit 2; }
done

cd "$ROOT/firmware/csi_recv"
idf build >/dev/null
for mac in "${macs[@]}"; do
    port="$(dev_path "$mac")"
    echo "== flash $mac ($port)"
    # USB re-enumerates on reset; usb_attach.sh brings the port back.
    idf -p "$port" flash >/dev/null
done
echo "done"
