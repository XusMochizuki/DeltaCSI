"""Align on shared packet identity; distinguish measurements, time estimates and annotations."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .recordings import BOARD_NAMES, FIELDS, HE_MASK, HE_TONES, ORDER, group_id, inputs, read_recording


@contextmanager
def destination(folder):
    """Publish only a completed, new dataset. Never overwrite the previous run."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; select a fresh --out directory")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".deltacsi-", dir=folder.parent) as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        yield out
        out.rename(folder)


def polar(a, b, t):
    # Shortest arc with a deterministic -pi choice for antipodal vectors.
    delta = (np.angle(b) - np.angle(a) + np.pi) % (2 * np.pi) - np.pi
    return ((1 - t) * np.abs(a) + t * np.abs(b)) * np.exp(1j * (np.angle(a) + t * delta))


def _write_receiver(rec, grid, target, interp, max_gap):
    seq, idx = np.unique(rec.seq, return_index=True)
    positions = np.searchsorted(seq, grid)
    right = np.minimum(positions, len(seq) - 1)
    exact = seq[right] == grid
    left = np.where(exact, right, np.maximum(positions - 1, 0))
    gap = seq[right] - seq[left]
    weight = (grid - seq[left]) / np.maximum(gap, 1)
    weight = np.clip(weight, 0, 1)
    fill = exact.copy()
    if interp == "linear":
        fill |= (gap > 0) & ((gap - 1 <= max_gap) if max_gap is not None else True)
        if max_gap is None:  # Original Xcsi union-mode nearest endpoint extrapolation.
            fill[:] = True
    il, ir = idx[left], idx[right]
    columns = HE_MASK if rec.iq.shape[1] == 242 else slice(None)
    # Chunk interpolation. Never re-quantize measured I/Q pairs or interpolate labels.
    for start in range(0, len(grid), 2048):
        sel = np.arange(start, min(start + 2048, len(grid)))
        sel = sel[fill[sel]]
        if not len(sel):
            continue
        a = rec.complex_at(il[sel])
        missing = ~exact[sel]
        if missing.any():
            m = sel[missing]
            a[missing] = polar(a[missing], rec.complex_at(ir[m]), weight[m, None].astype(np.float32))
        if isinstance(columns, slice):
            target[sel] = a
        else:
            target[np.ix_(sel, np.flatnonzero(columns))] = a
    fields = {}
    for k, v in {"ts_us": rec.ts, **rec.fields}.items():
        actual = k in ("flags", "frame_seq", "lo_mhz", "channel")
        use = exact if actual else fill
        f = np.full(len(grid), np.nan, dtype=np.float64 if k in ("ts_us", "frame_seq") else np.float32)
        w = weight[use]
        f[use] = v[il[use]] * (1 - w) + v[ir[use]] * w
        fields[k] = f
    labels = np.full(len(grid), -1, np.int64)
    labels[exact] = rec.labels[ir[exact]]
    return exact, labels, fields


def unpack(
    paths,
    out,
    *,
    kind="auto",
    span="common",
    interp="none",
    max_gap=10,
    group=None,
    allow_tail=False,
    mini_order="ri",
    max_frames=500_000,
):
    explicit = len(paths) > 1
    files = inputs(paths, group)
    if not explicit and len({group_id(p) for p in files}) > 1:
        raise ValueError(
            "directory contains different runs; choose --group or provide explicit receiver files"
        )
    if span not in ("common", "union") or interp not in ("none", "linear"):
        raise ValueError("unknown span or interpolation")
    if max_gap is not None and max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    streams = [read_recording(p, kind, allow_tail=allow_tail, mini_order=mini_order) for p in files]
    if len({r.kind for r in streams}) != 1:
        raise ValueError("mixed packet formats in one run; unpack each format separately")
    first = streams[0]
    mini = first.counter == "frame_index"
    if mini and len(streams) > 1:
        raise ValueError("CSI1 has no shared sequence; unpack each receiver separately")
    # The run can straddle 0xffffffff. Choose the nearest epoch relative to board A.
    origin = int(first.seq[0])
    for rec in streams:
        offset = int(rec.seq[0]) - origin
        rec.seq = rec.seq - ((offset + 2**31) // 2**32) * 2**32
    lo = (max if span == "common" else min)(int(r.seq[0]) for r in streams)
    hi = (min if span == "common" else max)(int(r.seq[-1]) for r in streams)
    n = hi - lo + 1
    if not 0 < n <= max_frames:
        raise ValueError(f"no overlap or sequence span {n} exceeds the {max_frames} frame limit")
    grid = np.arange(lo, hi + 1, dtype=np.int64)
    meta_path = first.path.parent / "meta.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta_path.is_file() and len({p.parent for p in files}) == 1)
        else {}
    )
    D = len(streams)
    k = first.iq.shape[1] if mini else 256
    tones = np.arange(k, dtype=np.int16) if mini else HE_TONES
    measured = np.ones(k, bool) if mini else HE_MASK
    valid = np.zeros((D, n), bool)
    labels = np.full((D, n), -1, np.int64)
    info = dict(
        schema=1,
        format=first.kind,
        sequence=first.counter,
        span=span,
        interp=interp,
        max_gap=max_gap,
        order=first.order,
        subcarrier_axis="packed_index" if mini else "he20",
        shape=[D, n, k],
        devices=[],
        meta=meta,
        range=[lo, hi],
    )
    if first.counter == "tx_seq":
        info["tx_seq"] = [lo, hi]
    fields = {f: np.full((D, n), np.nan, np.float32) for f in FIELDS}
    with destination(out) as folder:
        csi = np.lib.format.open_memmap(
            folder / "csi.npy", mode="w+", dtype=np.complex64, shape=(D, n, k)
        )
        try:
            for i, r in enumerate(streams):
                csi[i] = complex(np.nan, np.nan)
                valid[i], labels[i], cols = _write_receiver(r, grid, csi[i], interp, max_gap)
                for name, col in cols.items():
                    if name not in fields:
                        fields[name] = np.full((D, n), np.nan, col.dtype)
                    fields[name][i] = col
                stem = r.path.stem
                mac = stem
                if len(stem) == 12 and all(ch in "0123456789abcdefABCDEF" for ch in stem):
                    mac = ":".join(stem[j : j + 2] for j in range(0, 12, 2)).upper()
                board = BOARD_NAMES[ORDER.index(stem.upper())] if stem.upper() in ORDER else stem
                label = meta.get("devices", {}).get(mac, {}).get("label") or board
                received = int(valid[i].sum())
                gaps = np.diff(np.r_[-1, np.flatnonzero(valid[i]), n]) - 1
                info["devices"].append(
                    dict(
                        file=r.path.name,
                        mac=mac,
                        label=label,
                        received=received,
                        missing=n - received,
                        loss_pct=round(100 * (n - received) / n, 3),
                        longest_gap=int(gaps.max()),
                        duplicates=r.duplicates,
                        crc_errors=r.crc_errors,
                        tail_bytes=r.tail,
                    )
                )
            csi.flush()
        finally:
            del csi
        # A zero legacy label is meaningful in some experiments. -1 alone means unknown here.
        seen = (labels >= 0) & valid
        high = np.where(seen, labels, -1).max(0)
        low = np.where(seen, labels, 2**32).min(0)
        conflicts = (high >= 0) & (low != high)
        voted = np.where(conflicts, -1, high)
        if first.kind == "xcsi" and meta.get("deltacsi_label") is not None:
            voted[valid.any(0)] = int(meta["deltacsi_label"])
        info.update(all_received=int(valid.all(0).sum()), label_conflicts=int(conflicts.sum()))
        arrays = {
            "valid": valid,
            first.counter: grid,
            "subcarrier": tones,
            "tone_mask": measured,
            "device_labels": labels,
            "labels": voted,
            **fields,
        }
        for name, values in arrays.items():
            np.save(folder / f"{name}.npy", values, allow_pickle=False)
        (folder / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return info
