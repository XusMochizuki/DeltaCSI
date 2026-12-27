"""Build matched, non-overlapping D1 blocks. Uses raw records instead of any old training split."""

import json
from pathlib import Path

import numpy as np

from deltacsi.recordings import read_recording
from deltacsi.windows import POSITIONS

W = 64


def build(raw, out, guard=32):
    """Run 0 and 3 are occupied stationary repeats. Runs 1/2 are small/large motion."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if guard < 0:
        raise ValueError("negative edge guard")
    raw = Path(raw)
    samples = []
    runs = []
    aligned = 0
    for rid in range(4):
        name = f"run{rid}"
        paths = [raw / name / f"{rx}.bin" for rx in "abc"]
        rr = [read_recording(f, "delta500") for f in paths]
        lo = max(r.seq[0] for r in rr)
        hi = min(r.seq[-1] for r in rr)
        if hi < lo or hi - lo >= 500000 or any(r.duplicates for r in rr):
            raise ValueError(
                f"{name}: require matching, monotonic, unique sequences and at most 500000 frames"
            )
        seq = np.arange(lo, hi + 1)
        idx = np.array([np.searchsorted(r.seq, seq) for r in rr])
        valid = np.array([r.seq[ii] == seq for r, ii in zip(rr, idx)])
        lab = np.array([r.labels[ii] for r, ii in zip(rr, idx)])
        lab[~valid] = -1
        lo_lab = np.where(valid, lab, 2**32).min(0)
        high = lab.max(0)
        consensus = np.where(lo_lab == high, high, -1)
        # Explicit gaps do not create new windows. Position visits are identified on board 1
        # in arrival order (including labels on either side of a transport gap).
        v = rr[0]
        cuts = np.r_[0, np.flatnonzero(np.diff(v.labels) != 0) + 1, len(v.labels)]
        visit = 0
        lap = 0
        last = -1
        nr = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            key = int(v.labels[start])
            if key not in POSITIONS or end - start < 64:
                continue
            if key == 537 and last == 551:
                lap += 1
            last = key
            visit += 1
            valid_starts = []
            low = max(lo, v.seq[start] + guard)
            h = min(hi, v.seq[end - 1] - guard)
            cur = int(low - lo)
            while cur + W <= h - lo + 1:
                cols = slice(cur, cur + W)
                ok = valid[:, cols].all(0) & (consensus[cols] == key)
                if not ok.all():
                    cur += int(np.flatnonzero(~ok)[-1]) + 1
                    continue
                times = np.array([r.ts[ii[cols]] for r, ii in zip(rr, idx)])
                # Ensure contiguous actual packets, with no ambiguous repeated counter.
                assert all(np.all(np.diff(r.seq[ii[cols]]) == 1) for r, ii in zip(rr, idx))
                a = np.array([r.iq[ii[cols]] for r, ii in zip(rr, idx)])
                m = np.array(
                    [
                        np.column_stack([r.fields[f][ii[cols]] for f in ("rssi", "agc", "fft_gain")])
                        for r, ii in zip(rr, idx)
                    ]
                )
                samples.append((rid, lap, visit, key, *POSITIONS[key], int(seq[cur]), a, m, times))
                valid_starts.append(int(seq[cur]))
                cur += W
            nr.append((key, lap, len(valid_starts), int(end - start)))
        aligned += int(valid.all(0).sum())
        if not valid.all(0).any():
            raise ValueError(f"{name}: no joint packets")
        t = np.stack([r.ts[ii[valid.all(0)]] for r, ii in zip(rr, idx)])
        summaries = []
        for pair in [(1, 0), (2, 0), (2, 1)]:
            off = t[pair[0]] - t[pair[1]]
            # L1-robust binned drift between first and last 5 s.
            summaries.append(
                dict(
                    pair=list(pair),
                    median=float(np.median(off)),
                    percentiles=np.percentile(off, [1, 99]).tolist(),
                    drift=float(np.median(off[-500:]) - np.median(off[:500])),
                )
            )
        runs.append(
            dict(
                run=rid,
                name=name,
                coverage=int(len(seq)),
                all_real=int(valid.all(0).sum()),
                start=int(lo),
                end=int(hi),
                timestamp=[int(rr[0].ts[0]), int(rr[0].ts[-1])],
                rx_clock=summaries,
                gain=[
                    {f: float(np.median(r.fields[f])) for f in ("rssi", "agc", "fft_gain")} for r in rr
                ],
                segments=nr,
            )
        )
        print("run", rid, "joint packets", valid.all(0).sum())
    if not samples:
        raise ValueError("no complete 64-frame windows")
    run, lap, visit, key, x, y, seq, raw, metadata, times = map(np.array, zip(*samples))
    site = (x - 1) * 4 + y - 1
    activity = np.array([0, 1, 2, 0])[run]
    for r in range(4):
        if not np.all(np.diff(seq[run == r]) >= W):
            raise ValueError("overlapping windows")
        if np.bincount(site[run == r], minlength=12).min() < 5:
            raise ValueError(f"run{r}: each of the 12 points needs at least five complete windows")
        for s in range(12):
            if max(np.bincount(lap[(run == r) & (site == s)])) < 5:
                raise ValueError(f"run{r}: at least five windows per point in the same lap required")
    print("N, shape", len(run), raw.shape)
    counts = []
    for r in range(4):
        for b in range(int(lap[run == r].max() + 1)):
            cnt = np.bincount(site[(run == r) & (lap == b)], minlength=12)
            print("run", r, "lap", b, "counts", cnt, "min", cnt.min())
            counts.append(dict(run=r, lap=b, counts=cnt.tolist()))
    print("time intercept ms", [(a["timestamp"][0] - 10000 * a["start"]) / 1000 for a in runs])
    np.savez(
        out / "d1.npz",
        run=run,
        lap=lap,
        visit=visit,
        code=key,
        xy=np.c_[x, y],
        site=site,
        act=activity,
        seq=seq,
        iq=raw,
        meta=metadata,
        time=times,
    )
    report = dict(width=W, edge_guard=guard, runs=runs, counts=counts, aligned=aligned, total=len(run))
    (out / "collection.json").write_text(json.dumps(report, indent=2))
