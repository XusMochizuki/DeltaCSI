"""No hyperparameter search. Regress XY and, where all classes exist in training,
classify motion. All splits use exact same windows across modalities."""

import time

import numpy as np
from design import build, circ, data, folds, reduced_amp, report, row_scores, shape, write
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.tree import DecisionTreeClassifier


def features(d):
    a, u, q = build(d)
    am = reduced_amp(a)
    P = circ(q)
    dyn = P[..., 2:]
    # Phase curvature per chip; no simultaneous phase reference across receivers needed.
    curvature = circ(shape(u))

    def flat(z):
        return z.reshape(len(z), -1).astype("float64")

    A = flat(am)
    AP = np.c_[A, flat(P)]
    features = dict(
        A1=flat(am[:, 0]),
        A2=flat(am[:, 1]),
        A3single=flat(am[:, 2]),
        A13=flat(am[:, [0, 2]]),
        A=A,
        P=flat(P),
        AP=AP,
        AdP=np.c_[A, flat(dyn)],
        Acurv=np.c_[A, flat(curvature)],
        Meta=flat(np.concatenate([d["meta"].mean(2), d["meta"].std(2)], 2)),
        P13=flat(P[:, 1]),
        A13P13=np.c_[flat(am[:, [0, 2]]), flat(P[:, 1])],
    )
    return features


def scores(d, tr, te, cls, method, xtr, xte):
    # Scale using training data; no test-run normalization.
    m = xtr.mean(0)
    s = xtr.std(0)
    s = np.where(s < 1e-6, 1.0, s)
    xtr = (xtr - m) / s
    xte = (xte - m) / s
    if method == "ridge":
        groups = 12 * d["run"][tr] + d["site"][tr]
        ns = np.bincount(groups)
        weight = len(tr) / (np.count_nonzero(ns) * ns[groups])
        reg = Ridge(alpha=0.1 * xtr.shape[1], solver="cholesky")
        reg.fit(xtr, d["xy"][tr], sample_weight=weight)
        xy = reg.predict(xte)
        act = None
        if cls:
            reg.fit(
                xtr,
                np.eye(3)[d["act"][tr]],
                sample_weight=weight * np.where(d["act"][tr] == 0, 2 / 3, 4 / 3),
            )
            act = reg.predict(xte).argmax(1)
    elif method == "knn":
        dist = euclidean_distances(xte, xtr, squared=True)
        near = tr[np.argpartition(dist, 4, axis=1)[:, :5]]
        xy = d["xy"][near].mean(1)
        act = np.eye(3)[d["act"][near]].sum(1).argmax(1) if cls else None
    return row_scores(d, te, xy, act)


def main():
    d = data()
    X = features(d)
    rows = []
    for foldid, (split, fold, tr, te) in enumerate(folds(d)):
        t = time.time()
        cls = split in ("tail", "site")
        for method in ["ridge", "knn"]:
            for mode, feature in X.items():
                records = scores(d, tr, te, cls, method, feature[tr], feature[te])
                rows.extend(
                    dict(split=split, fold=fold, method=method, input=mode, seed=-1, **r)
                    for r in records
                )
        if cls:
            timeclf = DecisionTreeClassifier(max_depth=3, random_state=7)
            timeclf.fit(d["seq"][tr, None], d["act"][tr])
            motion = timeclf.predict(d["seq"][te, None])
        else:
            motion = None
        records = row_scores(d, te, np.tile([2.0, 2.5], (len(te), 1)), motion)
        rows.extend(
            dict(split=split, fold=fold, method="control", input="center_time", seed=-1, **r)
            for r in records
        )
        print("fold", split, fold, round(time.time() - t, 1), flush=True)
    write(rows, "classic.csv")
    report(rows)


if __name__ == "__main__":
    main()
