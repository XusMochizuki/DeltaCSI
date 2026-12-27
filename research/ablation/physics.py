"""Physical diagnostics, amplitude-only and phase counterfactuals on aligned raw D1."""

import numpy as np
from classic import scores
from design import build, circ, data, folds, reduced_amp, write
from summarize import per_class


def R(z):
    # z is a per-tone unit phasor for each frame. Zero amplitude has undefined phase.
    m = np.abs(z) > 0.5
    return np.where(m.sum(1) > 40, np.abs(z.sum(1)) / np.maximum(m.sum(1), 1), np.nan)


def physics(d):
    n = len(d["run"])
    out = []
    for start in range(0, n, 40):
        i = np.arange(start, min(start + 40, n))
        v = d["iq"][i]
        c = v[..., 1].astype(np.float32) + 1j * v[..., 0].astype(np.float32)
        u = c / np.maximum(np.abs(c), 1e-8)
        block = {}
        for j in range(3):
            block[f"R{j + 1}"] = np.nanmedian(R(u[:, j]), axis=1)
            block[f"amplitude{j + 1}"] = np.median(np.abs(c[:, j]), axis=(1, 2))
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            key = f"{a + 1}{b + 1}"
            matched = u[:, a, :-1] * u[:, b, :-1].conj()
            shifted = u[:, a, :-1] * u[:, b, 1:].conj()
            block["same" + key] = np.nanmedian(R(matched), axis=1)
            block["late" + key] = np.nanmedian(R(shifted), axis=1)
        for j, row in enumerate(i):
            out.append(
                dict(
                    run=int(d["run"][row]),
                    site=int(d["site"][row]),
                    **{k: float(x[j]) for k, x in block.items()},
                )
            )
    write(out, "phase_quality.csv")
    for r in [None, 0, 1, 2, 3]:
        report = {
            k: round(float(np.nanmedian([o[k] for o in out if r is None or o["run"] == r])), 4)
            for k in block
        }
        print("run", r, report, flush=True)
    # Independent diagnostic on the static repeats; does one point look more like itself?
    a, u, q = build(d)
    A = reduced_amp(a).reshape(n, -1)
    P = circ(q).reshape(n, -1)
    features = {"A": A, "P": P, "AP": np.c_[A, P]}
    # Compare normal, simulated constant phase rotations of test receivers, and lost timing.
    offsets = []
    rng = np.random.default_rng(406)
    angles = rng.uniform(-np.pi, np.pi, (24, 1, 2, 1, 1))
    for split, fold, tr, te in folds(d):
        if split not in ("static", "motion", "tail"):
            continue
        a0 = features["AP"][tr]
        for trial, phi in enumerate([None, *angles]):
            if trial == 0:
                ftest = features["AP"][te]
            else:
                p = P[te].reshape(len(te), 2, 21, 4).copy()
                w = (p[..., 0] + 1j * p[..., 1]) * np.exp(1j * phi[..., 0])
                p[..., 0], p[..., 1] = w.real, w.imag
                ftest = np.c_[A[te], p.reshape(len(te), -1)]
            for method in ("knn",):
                vals = scores(d, tr, te, False, method, a0.astype(float), ftest.astype(float))
                offsets.append(
                    dict(
                        split=split,
                        fold=fold,
                        trial=trial,
                        method=method,
                        error=per_class([{**x, "run": str(x["run"])} for x in vals], "error"),
                    )
                )
        x = np.array([v["error"] for v in offsets if v["fold"] == fold])
        print(
            split, fold, "unrotated", x[0], "rotated q10,median,q90", np.percentile(x[1:], [10, 50, 90])
        )
    write(offsets, "rotation.csv")


if __name__ == "__main__":
    physics(data())
