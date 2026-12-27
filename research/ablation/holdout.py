"""Compare occupied-only localization models across two disjoint sets of sessions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def dataset(train, test):
    """Each argument is one folder from windows/combine. Reject duplicated raw windows."""
    folders = [Path(p).resolve() for p in [*train, *test]]
    if not train or not test or len(folders) != len(set(folders)):
        raise ValueError("select distinct training and test directories")
    data, labels, sessions = [], [], []
    fingerprints = set()
    for i, folder in enumerate(folders):
        x = np.load(folder / "huge_data.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(folder / "huge_label.npy", allow_pickle=False)
        if not len(x) or x.dtype != np.int8 or x.shape[1:] != (3, 64, 484):
            raise ValueError("expected nonempty int8 [N,3,64,484]")
        if (
            y.shape != (len(x), 3)
            or y.dtype.kind not in "ui"
            or not (
                np.isin(y[:, 0], [1, 2, 3]).all()
                and np.isin(y[:, 1], [1, 2, 3, 4]).all()
                and np.isin(y[:, 2], [0, 1, 2]).all()
            )
        ):
            raise ValueError("expected 3 x 4 occupied positions and states 0/1/2")
        hashes = {hashlib.sha256(window).digest() for window in x}
        if i < len(train):
            fingerprints.update(hashes)
        elif hashes & fingerprints:
            raise ValueError("identical training and test windows found")
        data.append(x)
        labels.append(y)
        sessions.append(np.full(len(y), i))
    y = np.concatenate(labels).astype(np.int64)
    xy, act = y[:, :2], y[:, 2]
    group = np.concatenate(sessions)
    tr, te = np.flatnonzero(group < len(train)), np.flatnonzero(group >= len(train))
    if len(tr) < 2:
        raise ValueError("training standardization requires at least two windows")
    # Keep the state in the scoring key, so a stationary condition never disappears into motion.
    return (
        dict(
            iq=np.concatenate(data).reshape(-1, 3, 64, 242, 2),
            xy=xy,
            act=act,
            site=(xy[:, 0] - 1) * 4 + xy[:, 1] - 1,
            run=3 * group + act,
        ),
        tr,
        te,
    )


def compare(args):
    import torch
    from design import build, circ, reduced_amp, write
    from heads import run

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d, tr, te = dataset(args.train, args.test)
    if set(d["act"][tr]) != {0, 1, 2}:
        raise ValueError("include stationary, small and large motion in training")
    a, _, q = build(d)
    A = reduced_amp(a).reshape(len(a), -1)
    P = circ(q).reshape(len(q), -1)
    args.out.mkdir(exist_ok=False, parents=True)
    records = []
    for seed in args.seeds:
        for feature, matrix in (("A", np.c_[A, np.zeros_like(P)]), ("AP", np.c_[A, P])):
            for method in ("direct", "joint", "soft"):
                groups = run(d, matrix, tr, te, seed, method, args.epochs, True)
                for g in groups:
                    session, act = divmod(g.pop("run"), 3)
                    records.append(
                        dict(
                            seed=seed,
                            input=feature,
                            method=method,
                            session=session - len(args.train),
                            activity=act,
                            **g,
                        )
                    )
                print(
                    seed,
                    feature,
                    method,
                    "mean grid error",
                    round(np.mean([r["error"] for r in groups]), 4),
                )
    write(records, args.out / "holdout.csv")
    params = dict(
        occupied_only=True,
        train_n=len(tr),
        test_n=len(te),
        epochs=args.epochs,
        seeds=args.seeds,
        train=[p.name for p in args.train],
        test=[p.name for p in args.test],
    )
    (args.out / "experiment.json").write_text(json.dumps(params, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", nargs="+", type=Path, required=True)
    p.add_argument("--test", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--occupied-only",
        action="store_true",
        required=True,
        help="confirm every window contains a person, including activity 0",
    )
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    args = p.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        p.error("use positive epochs and distinct nonnegative seeds")
    compare(args)
