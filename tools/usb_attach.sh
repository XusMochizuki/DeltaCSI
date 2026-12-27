#!/usr/bin/env bash
# Keep ESP32-C6 USB-Serial-JTAG devices attached to WSL across resets.
# Every flash/reset re-enumerates the device; usbipd --auto-attach re-attaches it.
#
#   tools/usb_attach.sh 2-1 2-2 2-3
#   tools/usb_attach.sh stop       # stop all auto-attach loops started here
#
# Each busid must already be shared once from an admin shell on Windows:
#   usbipd bind --busid <busid>     (or: usbipd bind --force --busid <busid>)
set -euo pipefail

LOG_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/esp-csi"
mkdir -p "$LOG_DIR"

if [[ "${1:-}" == "stop" ]]; then
    for file in "$LOG_DIR"/usbipd-*.pid; do
        [[ -f "$file" ]] || continue
        read -r pid bus < "$file" || continue
        [[ "$pid" =~ ^[0-9]+$ && "$bus" =~ ^[0-9]+-[0-9]+$ ]] || continue
        if ps -p "$pid" -o args= | grep -Fq "usbipd.exe attach --wsl --busid $bus --auto-attach"; then
            kill "$pid" && echo "$bus: stopped"
        fi
    done
    exit 0
fi

busids=("$@")
if (( $# == 0 )); then echo "usage: $0 BUSID [BUSID ...]" >&2; exit 2; fi

for b in "${busids[@]}"; do
    [[ "$b" =~ ^[0-9]+-[0-9]+$ ]] || { echo "invalid bus id" >&2; exit 2; }
    if pgrep -f "usbipd.exe attach --wsl --busid $b --auto-attach" >/dev/null; then
        echo "$b: auto-attach already running"
        continue
    fi
    nohup usbipd.exe attach --wsl --busid "$b" --auto-attach >"$LOG_DIR/usbipd-$b.log" 2>&1 &
    echo "$! $b" >"$LOG_DIR/usbipd-$b.pid"
    echo "$b: auto-attach started (log: $LOG_DIR/usbipd-$b.log)"
done
