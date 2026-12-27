"""Fixed-budget paired 1D CNN trials with same width, initial weights and minibatches.
Run from the working folder of prepare.py. No user models/checkpoints loaded."""

import argparse
import time

import numpy as np
import torch
from design import build, data, folds, report, row_scores, write
from torch import nn


def channels(x):
    return torch.from_numpy(
        np.ascontiguousarray(x.transpose(0, 1, 3, 2).reshape(len(x), -1, 64), dtype="float32")
    )


def encode(q):
    return channels(np.concatenate([q.real, q.imag], axis=1))


def net():
    # Keep the input width fixed, even in the zero control.
    return nn.Sequential(
        nn.Conv1d(147, 48, 1),
        nn.BatchNorm1d(48),
        nn.SiLU(),
        nn.Conv1d(48, 48, 5, padding=2, groups=48),
        nn.BatchNorm1d(48),
        nn.SiLU(),
        nn.Conv1d(48, 32, 1),
        nn.BatchNorm1d(32),
        nn.SiLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 5),
    )


def run(seed, epochs, save, split_names=None, controls=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = data()
    a, u, q = build(d)
    del u
    amps = channels(a)
    # Inter-antenna phase differences as real and imaginary parts of a unit phasor.
    z = encode(q)
    # Remove a per-chain constant re-lock angle over the entire recording.
    delta = q[:, :, 1:] * np.conj(q[:, :, :-1])
    dz = encode(np.concatenate([delta[:, :, :1], delta], 2))
    del d["iq"]
    rows = []
    for num, (split, fold, tr, te) in enumerate(folds(d, neural=True)):
        if split_names and split not in split_names:
            continue
        tic = time.time()
        m = amps[tr].mean((0, 2), keepdim=True)
        s = amps[tr].std((0, 2), keepdim=True).clamp(min=0.001)
        A = (amps - m) / s
        y = torch.tensor((d["xy"] - np.array([2, 2.5])) / [1, 1.5], dtype=torch.float32)
        cls = torch.tensor(d["act"], dtype=torch.long)

        # Scaling of both real/imag channels fitted on training only.
        def norm(x):
            return (x - x[tr].mean((0, 2), keepdim=True)) / x[tr].std((0, 2), keepdim=True).clamp(
                min=0.05
            )

        P = norm(z)
        D = norm(dz)
        junk = P.clone()
        rng = np.random.default_rng(seed * 100 + num)
        for idx in (tr, te):
            junk[idx] = P[rng.permutation(idx)]
        # Equalize contribution of each (run,position) rather than counting long holds repeatedly.
        groups = d["run"] * 12 + d["site"]
        sizes = np.bincount(groups[tr], minlength=48)
        weights = torch.tensor(
            len(tr) / (np.count_nonzero(sizes) * np.maximum(1, sizes[groups])), dtype=torch.float32
        )
        # Halve the repeated static class in the classification component.
        wt_cls = weights * torch.where(cls == 0, 2 / 3, 4 / 3)
        has_cls = split in ("tail", "site4")
        order = np.random.default_rng(seed + num * 999)
        batches = [torch.from_numpy(order.permutation(tr)) for e in range(epochs)]
        modes = [("A", torch.zeros_like(P)), ("AP", P), ("A_shuffle", junk), ("AdP", D)]
        masks = {"rx1": [0], "rx2": [1], "rx3": [2], "rx13": [0, 2]}
        if controls:
            modes += [(label, torch.zeros_like(P)) for label in masks if label in controls]
        for mode, p in modes:
            if controls and mode not in controls:
                continue
            torch.manual_seed(seed)
            model = net()
            opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
            aa = A
            if mode in masks:
                aa = A.clone()
                for sensor in range(3):
                    if sensor not in masks[mode]:
                        aa[:, sensor * 21 : (sensor + 1) * 21] = 0
            x = torch.cat([aa, p], dim=1)
            model.train()
            for ix in batches:
                for b in ix.split(64):
                    pred = model(x[b])
                    loss = (((pred[:, :2] - y[b]) ** 2).mean(1) * weights[b]).mean()
                    if has_cls:
                        loss = (
                            loss
                            + 0.4
                            * (
                                nn.functional.cross_entropy(pred[:, 2:], cls[b], reduction="none")
                                * wt_cls[b]
                            ).mean()
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                schedule.step()
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(x[k]) for k in torch.from_numpy(te).split(128)]).numpy()
            xy = pred[:, :2] * [1, 1.5] + [2, 2.5]
            assert np.isfinite(xy).all()
            scores = row_scores(d, te, xy, pred[:, 2:].argmax(1) if has_cls else None)
            rows.extend(
                [
                    dict(split=split, fold=fold, method="CNN", input=mode, seed=seed, **it)
                    for it in scores
                ]
            )
        print(seed, split, fold, "seconds", round(time.time() - tic, 1), flush=True)
        write(rows, save)
    report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--prefix", default="cnn")
    p.add_argument("--only", nargs="+")
    p.add_argument("--controls", nargs="+")
    args = p.parse_args()
    for seed in args.seeds:
        run(seed, args.epochs, args.prefix + str(seed) + ".csv", args.only, args.controls)
