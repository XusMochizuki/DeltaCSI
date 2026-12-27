"""Paired experiment with the repository's actual Cascade network.
D1 dynamic windows only. Compare phase input versus equal width zero or shuffled phase.
No true label enters inference. No model is selected on a test fold."""

import argparse
import time

import numpy as np
import torch
from design import build, data, folds, report, row_scores, write

from deltacsi.learning.models_cascade import create_cascade_csi


def fit(d, tr, te, A, P, seed, mode, n_epochs):
    rng = np.random.default_rng(seed)
    x = (A - A[tr].mean()) / (A[tr].std() + 1e-8)
    if mode == "A":
        p = torch.zeros_like(P)
    elif mode == "A_shuffle":
        p = P.clone()
        perm = np.random.default_rng(seed + 400)
        for ix in [tr, te]:
            p[ix] = P[perm.permutation(ix)]
    elif mode == "AP":
        p = P
    else:
        raise ValueError(mode)
    # Missing human was never recorded: keep 1/2 ('small','large') and mask out 0 for this analysis.
    gt = torch.tensor(d["act"], dtype=torch.long)
    target = torch.tensor((d["xy"] - 1) / [2, 3], dtype=torch.float32)
    torch.manual_seed(seed)
    model = create_cascade_csi(
        amp_channels=63,
        phase_channels=42,
        use_phase=True,
        freq_compress=False,
        det_hidden=96,
        loc_hidden=96,
        use_attention=True,
        use_tcbn=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    for ep in range(n_epochs):
        model.train()
        sh = rng.permutation(tr)
        for b in np.array_split(sh, int(np.ceil(len(sh) / 64))):
            inp = {"amp": x[b], "phase": p[b]}
            targets = {"activity": gt[b], "detection": (gt[b] > 0).long(), "localization": target[b]}
            out = model.forward_train(inp, targets)
            loss = model.get_loss(out, targets)["total"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pred = []
        acts = []
        for b in np.array_split(te, int(np.ceil(len(te) / 96))):
            out = model({"amp": x[b], "phase": p[b]})
            pred.append(out["localization"].numpy())
            acts.append(out["activity"].argmax(1).numpy())
        pred = np.concatenate(pred) * [2, 3] + 1
        acts = np.concatenate(acts)
        assert np.isfinite(pred).all()
    return (
        row_scores(d, te, pred, None),
        len([k for k in acts if k == 0]),
        sum(w.numel() for w in model.parameters()),
    )


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = data()
    a, _, q = build(d)

    def shape(x):
        return torch.from_numpy(
            np.ascontiguousarray(x.transpose(0, 2, 1, 3).reshape(len(x), 64, -1), dtype=np.float32)
        )

    A = shape(a)
    P = shape(np.angle(q) / np.pi)
    del d["iq"]
    for seed in args.seeds:
        rows = []
        for kind, fold, tr, te in folds(d):
            if kind not in args.only:
                continue
            tr = tr[d["act"][tr] != 0]
            te = te[d["act"][te] != 0]
            if not len(tr) or not len(te):
                continue
            for mode in args.controls:
                tic = time.time()
                scored, misses, param = fit(d, tr, te, A, P, seed, mode, args.epochs)
                rows.extend(
                    dict(
                        split=kind,
                        fold=fold,
                        method="Cascade",
                        input=mode,
                        seed=seed,
                        n_target_misses=misses,
                        n_params=param,
                        **x,
                    )
                    for x in scored
                )
                write(rows, args.prefix + str(seed) + ".csv")
                print(
                    seed,
                    kind,
                    fold,
                    mode,
                    len(tr),
                    len(te),
                    round(np.mean([x["error"] for x in scored]), 4),
                    "misses",
                    misses,
                    "params",
                    param,
                    "sec",
                    round(time.time() - tic, 2),
                    flush=True,
                )
        report(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--prefix", default="cascade")
    ap.add_argument("--controls", nargs="+", default=["A", "AP", "A_shuffle"])
    ap.add_argument("--only", nargs="+", default=["tail", "motion"])
    run(ap.parse_args())
