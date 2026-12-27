"""Predeclared folds and features. All labels and arrays are read locally only."""

import csv
from pathlib import Path

import numpy as np


def data():
    with np.load("d1.npz") as f:
        return {k: f[k] for k in f.files}


def folds(d, neural=False):
    r, s, lap = d["run"], d["site"], d["lap"]
    ids = np.arange(len(r))
    # No train/test windows in common. Keep the previous (easy) condition as reference.
    tr = []
    te = []
    for g in np.unique(np.stack([r, lap, s], 1), axis=0):
        ix = ids[(r == g[0]) & (lap == g[1]) & (s == g[2])]
        if len(ix) < 5:
            continue
        tr.extend(ix[: int(len(ix) * 0.6)])
        te.extend(ix[int(np.ceil(len(ix) * 0.8)) :])
    yield "tail", "tail", np.array(tr), np.array(te)
    for a, b, n in [(0, 3, "static"), (3, 0, "static"), (1, 2, "motion"), (2, 1, "motion")]:
        yield n, f"{a}to{b}", ids[r == a], ids[r == b]
    # Separate all 12 cells. The NN uses four fixed, spatially balanced groups of 3 positions.
    sid = (d["xy"][:, 1] - 1 + (d["xy"][:, 0] - 1)) % 4 if neural else s
    for site in np.unique(sid):
        yield "site4" if neural else "site", str(site), ids[sid != site], ids[sid == site]


def build(d):
    # Match Analyzer's 0::12 selection of 21 of 242 active tones.
    iq = d["iq"][:, :, :, ::12, :]
    z = iq[..., 1].astype(np.float32) + 1j * iq[..., 0].astype(np.float32)
    a = np.abs(z)
    u = z / np.maximum(a, 1e-8)
    q = u[:, 0:1] * np.conj(u[:, 1:])
    return a, u, q


def reduced_amp(a):
    # RX, tone, [absolute amplitude, within-window variation, lag-1 and lag-8 variation].
    return np.stack(
        [
            a.mean(2),
            a.std(2),
            np.abs(np.diff(a, axis=2)).mean(2),
            np.abs(a[:, :, 8:] - a[:, :, :-8]).mean(2),
        ],
        axis=-1,
    )


def circ(q):
    # Circular mean and short-term phase differences. No linear unwrapping or angle averaging.
    mu = q.mean(2)
    dyn = np.stack([np.abs(q[:, :, k:] - q[:, :, :-k]).mean(2) for k in (1, 8)], axis=-1)
    return np.concatenate([mu.real[..., None], mu.imag[..., None], dyn], axis=-1)


def shape(q):
    # Phase curvature cancels a common phase and a linear-in-bin phase ramp, except across DC.
    # 0:11 selected neg. tones, 11:21 positive. Do not difference across the gap.
    def within(b):
        return b[:, :, :, 2:] * b[:, :, :, :-2] * np.conj(b[:, :, :, 1:-1]) ** 2

    return np.concatenate([within(q[:, :, :, :11]), within(q[:, :, :, 11:])], axis=-1)


def row_scores(d, indices, xy, action=None):
    """One score per recording and position, pooling repeat visits within the same run."""
    rows = []
    for r, s in np.unique(np.stack((d["run"][indices], d["site"][indices]), axis=1), axis=0):
        m = (d["run"][indices] == r) & (d["site"][indices] == s)
        keep = indices[m]
        dist = np.linalg.norm(xy[m] - d["xy"][keep], axis=1)
        rows.append(
            dict(
                run=int(r),
                site=int(s),
                n=int(len(keep)),
                error=float(dist.mean()),
                hit=float(np.mean(dist <= 0.5)),
                acc=float(np.mean(action[m] == d["act"][keep])) if action is not None else "",
            )
        )
    return rows


def write(rows, name):
    with Path(name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows):
    # Each class receives equal weight in the activity score. Static repeats share a class.
    def avg(rows, k):
        vals = [float(x[k]) for x in rows if x[k] != ""]
        return np.mean(vals) if vals else np.nan

    def macro(k):
        groups = ([0, 3], [1], [2])
        values = [avg([x for x in rows if int(x["run"]) in group], k) for group in groups]
        return np.nanmean(values) if np.isfinite(values).any() else np.nan

    return np.array([macro("error"), macro("hit"), macro("acc")])


def report(rows):
    for split in dict.fromkeys(x["split"] for x in rows):
        for method in dict.fromkeys(x["method"] for x in rows):
            shown = {}
            for inp in dict.fromkeys(x["input"] for x in rows):
                sel = [
                    x
                    for x in rows
                    if x["method"] == method and x["split"] == split and x["input"] == inp
                ]
                if not sel:
                    continue
                avg = aggregate(sel)
                shown[inp] = "/".join(f"{v:.3f}" for v in avg[[0, 2]] if not np.isnan(v))
            if shown:
                print(split, method, shown, flush=True)
