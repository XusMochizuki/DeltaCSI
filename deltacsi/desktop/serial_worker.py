"""Monitor consumer for the same DeltaAX stream used by the headless CLI."""

import queue
import struct

from serial import Serial

from ..capture import record


def serial_worker(device, plot_queue, key_value, stop_event, run):
    def observe(packet):
        seq = struct.unpack_from("<I", packet)[0]
        im, re = struct.unpack_from("bb", packet, 24)
        device.frame_cnt += 1
        try:
            plot_queue.put_nowait((seq, abs(complex(re, im))))
        except queue.Full:
            pass  # Plot pressure must not cost disk records.

    path = run / f"CSI_{run.name}_{device.id}.bin"
    try:
        with Serial(device.port, 921600, timeout=0.2, write_timeout=1) as ser, path.open("xb") as f:
            record(ser, f, "delta500", stop_event, lambda: key_value.value, observe=observe)
    except Exception as exc:
        stop_event.set()
        print(f"{device.port}: {exc}", flush=True)
