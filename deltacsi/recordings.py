"""File formats from Xcsi, DeltaAX, Analyzer and the DeltaAX mini collector.

All frame sizes below include the *disk* label if present. Serial framing is
separate, see capture.py. Numeric fields use explicit little-endian layouts.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import xcsi
from .bench import BOARD_NAMES as BOARD_NAMES
from .bench import ORDER as ORDER

HE_TONES = np.arange(-128, 128, dtype=np.int16)
HE_MASK = (abs(HE_TONES) >= 2) & (abs(HE_TONES) <= 122)
# A 528 B header exists in two revisions. Distinguish the historical
# device/sender bytes from the later RSSI + gain layout, not the IQ array.
PREFIX = [("label", "<u4"), ("seq", "<u4")]
RADIO = [("rssi", "i1"), ("agc", "u1"), ("fft_gain", "u1"), ("channel", "u1")]
TAIL = [("ts_us", "<u4")]
MINI = [
    ("label", "<i4"),
    ("magic", "S4"),
    ("length", "<u2"),
    ("version", "u1"),
    ("flags", "u1"),
    ("ts_us", "<u4"),
    ("channel", "u1"),
    *RADIO[:3],
]


def layout(fields, width):
    return np.dtype([*fields, ("iq", "i1", (width, 2))])


DTYPES = {
    "delta528": layout(PREFIX + RADIO + TAIL, 256),
    "old528": layout(
        PREFIX + [("device_id", "u1"), ("sender_id", "u1"), ("rssi", "i1"), ("channel", "u1")] + TAIL,
        256,
    ),
    "delta500": layout(PREFIX + RADIO + TAIL, 242),
    "delta504": layout(PREFIX + [("seq_copy", "<u4")] + RADIO + TAIL, 242),
    "mini244": layout(MINI, 112),
    "mini248": layout(MINI, 114),
}
KINDS = ("auto", "xcsi", *DTYPES)
FIELDS = ("rssi", "agc", "fft_gain", "channel", "temp_c", "noise_floor")


@dataclass
class Recording:
    path: Path
    kind: str
    counter: str
    seq: np.ndarray
    ts: np.ndarray
    labels: np.ndarray
    iq: np.ndarray
    fields: dict[str, np.ndarray]
    order: str = "ir"
    crc_errors: int = 0
    tail: int = 0
    duplicates: int = 0

    def complex_at(self, indices):
        v = self.iq[indices].astype(np.float32)
        re, im = (1, 0) if self.order == "ir" else (0, 1)
        return v[..., re] + 1j * v[..., im]


def detect(path):
    path = Path(path)
    with path.open("rb") as f:
        sample = f.read(65536)
    if not sample:
        raise ValueError(f"{path.name}: empty recording")
    if xcsi.MAGIC in sample and any(e[0] == "frame" for e in xcsi.Parser().feed(sample)):
        return "xcsi"
    if sample[4:8] == b"CSI1" and len(sample) >= 12:
        n, ver = struct.unpack_from("<HB", sample, 8)
        if n in (224, 228) and ver == 1:
            return f"mini{n + 20}"
        raise ValueError(f"{path.name}: unsupported CSI1 length/version {n}/{ver}")
    # File size alone is ambiguous, e.g. 500*132 == 528*125.
    matches = []
    for kind in ("delta500", "delta504", "delta528"):
        dt = DTYPES[kind]
        n = len(sample) // dt.itemsize
        if n < 2:
            continue
        r = np.frombuffer(sample, dt, n)
        gap = np.diff(r["seq"])
        if not np.all((r["channel"] >= 1) & (r["channel"] <= 14)):
            continue
        if np.mean((gap > 0) & (gap < 1_000_000)) < 0.5 or np.mean(gap < 1_000_000) < 0.9:
            continue
        if kind == "delta504" and not np.all(r["seq_copy"] == r["seq"]):
            continue
        if kind == "delta528" and np.median(r["fft_gain"]) >= 128 and np.median(r["rssi"]) >= 0:
            kind = "old528"
        matches.append(kind)
    if len(matches) != 1:
        raise ValueError(f"{path.name}: cannot reliably identify the format, specify --format")
    return matches[0]


def _read_xcsi(path, allow_tail):
    parser = xcsi.Parser()
    headers, buf = [], bytearray()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            for ev in parser.feed(block):
                if ev[0] != "frame":
                    continue
                _, h, body = ev
                if len(body) != 512:
                    raise ValueError(f"{path.name}: only HE20 512-byte Xcsi frames are supported")
                headers.append(h)
                buf.extend(body)
    if not headers:
        raise ValueError(f"{path.name}: no CRC-valid frames, CRC errors={parser.crc_errors}")
    if parser.buf and not allow_tail:
        raise ValueError(f"{path.name}: trailing partial Xcsi frame ({len(parser.buf)} bytes)")

    def column(k):
        return np.asarray([getattr(h, k) for h in headers])

    fields = {f: column("agc_gain" if f == "agc" else f) for f in FIELDS}
    fields.update({k: column(k) for k in ("frame_seq", "flags", "lo_mhz")})
    return Recording(
        path,
        "xcsi",
        "tx_seq",
        column("tx_seq"),
        column("timestamp_us"),
        np.full(len(headers), -1, np.int64),
        np.frombuffer(buf, np.int8).reshape(-1, 256, 2),
        fields,
        crc_errors=parser.crc_errors,
        tail=len(parser.buf),
    )


def unwrap(values, name):
    """Only accept forward uint32 deltas. Reject resets instead of allocating a 2**32 grid."""
    raw = np.asarray(values, dtype=np.int64)
    steps = np.diff(raw) % (1 << 32)
    if np.any(steps >= 1 << 31):
        raise ValueError(f"{name} moved backwards (reset/reordering); split the recording")
    return raw[0] + np.r_[0, np.cumsum(steps)]


def read_recording(path, kind="auto", *, allow_tail=False, mini_order="ri"):
    path = Path(path)
    if kind == "auto":
        kind = detect(path)
    if kind == "xcsi":
        rec = _read_xcsi(path, allow_tail)
    else:
        dt = DTYPES[kind]
        n, tail = divmod(path.stat().st_size, dt.itemsize)
        if n == 0 or (tail and not allow_tail):
            raise ValueError(f"{path.name}: {n} complete records, {tail} trailing bytes; check format")
        r = np.memmap(path, dtype=dt, mode="r", shape=(n,))
        mini = kind.startswith("mini")
        if mini and not (
            np.all(r["magic"] == b"CSI1")
            and np.all(r["version"] == 1)
            and np.all(r["length"] == dt.itemsize - 20)
        ):
            raise ValueError(f"{path.name}: inconsistent CSI1 packet")
        if kind == "delta504" and not np.array_equal(r["seq_copy"], r["seq"]):
            raise ValueError(f"{path.name}: repeated sequence does not match")
        fields = {k: r[k] for k in FIELDS if k in dt.names}
        rec = Recording(
            path,
            kind,
            "frame_index" if mini else "rx_id",
            np.arange(n) if mini else r["seq"],
            r["ts_us"],
            r["label"].astype(np.int64),
            r["iq"],
            fields,
            order=mini_order if mini else "ir",
            tail=tail,
        )
    rec.seq = unwrap(rec.seq, f"{path.name}: sequence")
    rec.ts = unwrap(rec.ts, f"{path.name}: timestamp")
    rec.duplicates = int(np.count_nonzero(np.diff(rec.seq) == 0))
    return rec


def group_id(p):
    m = re.fullmatch(r"CSI_(\d+)(?:_(\d{6})_dev\d+|_.+)", p.stem)
    return "_".join(x for x in m.groups() if x) if m else None


def inputs(paths, group=None):
    """Preserve explicit argument order. Folder input uses board order then file name."""
    paths = list(map(Path, paths))
    if len(paths) == 1 and paths[0].is_dir():

        def key(p):
            stem = p.stem.upper()
            return (
                ORDER.index(stem) if stem in ORDER else len(ORDER),
                re.sub(r"\d+", lambda x: x[0].zfill(16), stem),
            )

        paths = sorted(paths[0].glob("*.bin"), key=key)
    if group is not None:
        paths = [p for p in paths if group_id(p) == group]
    if not paths or not all(p.is_file() for p in paths):
        raise ValueError("expected an existing recording or directory with matching .bin files")
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("the same file was selected twice")
    return paths
