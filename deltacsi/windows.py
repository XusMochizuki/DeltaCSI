"""Make supervised Analyzer windows from aligned recordings without crossing label boundaries."""

import json
from pathlib import Path

import numpy as np

from .align import destination

# Analyzer/src/save_to_npy_new.py. Keyboard scan codes are position IDs, not activity classes.
POSITIONS = {
    537: (1, 1),
    538: (1, 2),
    539: (1, 3),
    540: (1, 4),
    562: (2, 1),
    568: (2, 2),
    550: (2, 3),
    563: (2, 4),
    546: (3, 1),
    564: (3, 2),
    549: (3, 3),
    551: (3, 4),
}


def as_interleaved(csi):
    """complex array -> signed [imaginary, real] bytes used by Analyzer."""
    if not np.isfinite(csi).all():
        raise ValueError("cannot quantize missing samples")
    pairs = np.stack([csi.imag, csi.real], axis=-1)
    return np.rint(pairs).clip(-128, 127).astype(np.int8).reshape(*csi.shape[:-1], -1)


def windows(
    source, out, *, size=64, step=None, activity=None, include_zero=False, label=None, min_valid=1.0
):
    if step is None:
        step = size
    if size <= 0 or step <= 0 or not 0 < min_valid <= 1:
        raise ValueError("size/step must be positive and min_valid must be in (0,1]")
    source = Path(source)
    info = json.loads((source / "info.json").read_text(encoding="utf-8"))

    def load(name):
        return np.load(source / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    values, valid, mask, labels = map(load, ("csi", "valid", "tone_mask", "labels"))
    idx = np.flatnonzero(mask)
    d, t, k = values.shape
    if valid.shape != (d, t) or mask.shape != (k,) or labels.shape != (t,):
        raise ValueError("inconsistent aligned arrays")
    if activity is not None and (activity not in (0, 1, 2) or d != 3 or len(idx) != 242 or size != 64):
        raise ValueError("Analyzer expects 3 receivers, 64 frames and 242 HE20 tones; activity 0/1/2")
    if label is not None:
        if (
            not 0 <= label <= 0xFFFFFFFF
            or np.any((labels >= 0) & (labels != label))
            or info["label_conflicts"]
        ):
            raise ValueError("explicit label would overwrite recorded labels or conflicts")
        labels = np.full(t, label, np.int64)
    starts = []
    targets = []
    edges = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, t]
    for start, end in zip(edges[:-1], edges[1:]):
        value = int(labels[start])
        if value < 0 or (value == 0 and not include_zero and info["sequence"] != "frame_index"):
            continue
        if activity is not None and value not in POSITIONS:
            continue
        for off in range(start, end - size + 1, step):
            if (valid[:, off : off + size].mean(1) < min_valid).any():
                continue
            if not np.isfinite(values[:, off : off + size, :][:, :, idx]).all():
                continue
            starts.append(off)
            targets.append((*POSITIONS[value], activity) if activity is not None else value)
    if not starts:
        raise ValueError(
            "no eligible windows: check labels, --size, --include-zero, gaps or position map"
        )
    shape = (len(starts), d, size, 2 * len(idx))
    name = "huge" if activity is not None else "window"
    with destination(out) as folder:
        data = np.lib.format.open_memmap(folder / f"{name}_data.npy", mode="w+", dtype="i1", shape=shape)
        try:
            for row, off in enumerate(starts):
                data[row] = as_interleaved(values[:, off : off + size, :][:, :, idx])
            data.flush()
        finally:
            del data
        np.save(
            folder / f"{name}_label.npy",
            np.array(targets, dtype=np.int32 if activity is not None else np.int64),
        )
        np.save(folder / "start_seq.npy", load(info["sequence"])[starts])
        manifest = dict(
            source_files=[item["file"] for item in info["devices"]],
            shape=shape,
            size=size,
            step=step,
            min_valid=min_valid,
            activity=activity,
            format=info["format"],
            label_source="explicit" if label is not None else "recording",
        )
        (folder / "windows.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def combine(sources, out):
    """Join complete Analyzer runs without losing the origin of each window."""
    sources = [Path(s) for s in sources]
    if len(sources) < 2 or len({p.resolve() for p in sources}) != len(sources):
        raise ValueError("select at least two distinct input datasets")
    chunks = []
    groups = []
    for i, p in enumerate(sources):
        x = np.load(p / "huge_data.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(p / "huge_label.npy", allow_pickle=False)
        if x.shape[1:] != (3, 64, 484) or x.dtype != np.int8 or not len(x):
            raise ValueError(f"{p}: expected non-empty int8 [N,3,64,484]")
        if y.shape != (len(x), 3) or y.dtype.kind not in "iu" or not np.isin(y[:, 2], [0, 1, 2]).all():
            raise ValueError(f"{p}: expected [N,3] x/y/activity labels")
        if (p / "run_id.npy").exists():
            raise ValueError(f"{p} already contains multiple runs; select its original inputs")
        groups.append({"run_id": i, "name": p.name, "windows": len(x)})
        chunks.append((x, y))
    shape = (sum(len(x) for x, y in chunks), 3, 64, 484)
    manifest = {"shape": shape, "runs": groups}
    with destination(out) as folder:
        data = np.lib.format.open_memmap(folder / "huge_data.npy", mode="w+", dtype="i1", shape=shape)
        try:
            pos = 0
            for x, _ in chunks:
                data[pos : pos + len(x)] = x
                pos += len(x)
            data.flush()
        finally:
            del data
        np.save(folder / "huge_label.npy", np.concatenate([y for _, y in chunks]))
        np.save(folder / "run_id.npy", np.repeat(np.arange(len(chunks)), [len(x) for x, _ in chunks]))
        (folder / "runs.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return manifest
