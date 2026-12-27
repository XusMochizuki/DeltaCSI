"""Capture from explicitly chosen receivers only; never probe unrelated serial ports."""

import json
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event

from . import xcsi
from .recordings import DTYPES

WIRE = ("xcsi", "delta500", "delta528", "mini244", "mini248")


class Packets:
    """Incremental serial decoder producing exactly the bytes to save after a disk label."""

    def __init__(self, kind):
        if kind not in WIRE:
            raise ValueError(f"no serial protocol for {kind}")
        self.kind = kind
        self.rejected = 0
        self.decoder = xcsi.Parser()
        self.buf = bytearray()
        if kind != "xcsi":
            self.length = DTYPES[kind].itemsize - 4
            self.mini = kind.startswith("mini")
            self.magic = b"CSI1" if self.mini else (b"[CSI]:" if kind == "delta500" else b"[CSI]")
            self.end = b"" if self.mini else b"[END]\n"
            self.total = self.length if self.mini else len(self.magic) + self.length + len(self.end)

    def feed(self, data):
        if self.kind == "xcsi":
            for event in self.decoder.feed(data):
                if event[0] == "frame":
                    _, h, raw = event
                    frame = struct.pack(xcsi.HDR_FMT, *h) + raw
                    yield frame + struct.pack("<I", zlib.crc32(frame))
            self.rejected = self.decoder.crc_errors
            return
        self.buf.extend(data)
        while self.buf:
            pos = self.buf.find(self.magic)
            if pos < 0:
                del self.buf[: max(0, len(self.buf) - len(self.magic) + 1)]
                return
            del self.buf[:pos]
            if len(self.buf) < self.total:
                return
            if self.mini:
                good = struct.unpack_from("<HB", self.buf, 4) == (self.length - 16, 1)
            else:
                good = self.buf[self.total - len(self.end) : self.total] == self.end
            if not good:
                self.rejected += 1
                del self.buf[:1]
                continue
            start = 0 if self.mini else len(self.magic)
            payload = bytes(self.buf[start : start + self.length])
            del self.buf[: self.total]
            yield payload


def record(stream, output, kind, stop, label, *, observe=None, deadline=None):
    packetizer = Packets(kind)
    cmd_end = b"\n" if kind.startswith("mini") else b"\r"
    count = 0
    try:
        if kind != "xcsi":
            stream.write(b"start" + cmd_end)
        while not stop.is_set() and (deadline is None or time.monotonic() < deadline):
            data = stream.read(min(65536, max(1, stream.in_waiting)))
            for payload in packetizer.feed(data):
                if kind != "xcsi":
                    output.write(struct.pack("<i" if kind.startswith("mini") else "<I", label()))
                output.write(payload)
                count += 1
                if observe is not None:
                    observe(payload)
                if count % 100 == 0:
                    output.flush()
    except Exception:
        stop.set()
        raise
    finally:
        if kind != "xcsi":
            stream.write(b"stop" + cmd_end)
        output.flush()
    return {"frames": count, "rejected": packetizer.rejected}


def capture(ports, out, *, kind, seconds, label=None, gamepad=False):
    import serial

    if kind not in WIRE or not ports or len({p.casefold() for p in ports}) != len(ports):
        raise ValueError("select a protocol and distinct receiver ports")
    if kind.startswith("mini") and len(ports) > 1:
        raise ValueError("CSI1 only supports a single receiver per run")
    if not 0 < seconds < float("inf"):
        raise ValueError("use a positive --seconds duration")
    if gamepad and (kind == "xcsi" or label is not None):
        raise ValueError("--gamepad requires DeltaAX or CSI1 without a fixed --label")
    if gamepad:
        import multiprocessing as mp
        from importlib.util import find_spec

        from .desktop.gamepad_support import use_gamepad

        if find_spec("pygame") is None:
            raise ValueError("--gamepad requires uv run --extra desktop")
    if label is None:
        label = -1 if kind.startswith("mini") else (None if kind == "xcsi" else 0)
    if label is not None:
        bounds = (-1, 2**31 - 1) if kind.startswith("mini") else (0, 2**32 - 1)
        if not bounds[0] <= label <= bounds[1]:
            raise ValueError("invalid label for protocol")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    stop = Event()
    meta = {"protocol": kind, "deltacsi_label": label, "devices": {}, "complete": False}

    def save():
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    save()
    with ExitStack() as stack:
        if gamepad:
            current = mp.Value("i", label)
            stack.callback(use_gamepad(current, mini=kind.startswith("mini")))
            meta.update(gamepad=True, deltacsi_label=None)

        def current_label():
            return current.value if gamepad else label

        streams = []
        for i, port in enumerate(ports):
            name = f"rx{i + 1}"
            chan = stack.enter_context(serial.Serial(port, 921600, timeout=0.1, write_timeout=1))
            file = stack.enter_context((out / f"{name}.bin").open("xb"))
            streams.append((name, chan, file))
            meta["devices"][name] = {"label": port}
        save()
        with ThreadPoolExecutor(max_workers=len(streams)) as pool:
            deadline = time.monotonic() + seconds
            jobs = {
                n: pool.submit(record, chan, f, kind, stop, current_label, deadline=deadline)
                for n, chan, f in streams
            }
            try:
                while not all(job.done() for job in jobs.values()):
                    time.sleep(0.05)
                for n, j in jobs.items():
                    meta["devices"][n].update(j.result())
                if not all(d["frames"] for d in meta["devices"].values()):
                    raise ValueError("no frames on one or more ports; check firmware and protocol")
                meta["complete"] = True
            finally:
                stop.set()
                save()
    return meta
