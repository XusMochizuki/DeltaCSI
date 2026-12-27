"""Keep trunk, weights and optimizer fixed. Vary only which task losses and which condition
are allowed. This isolates routing, not a benchmark of specific production architectures."""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from design import build, circ, data, folds, reduced_amp, row_scores, write
from torch import nn


def splits(d):
    r, s, act = d["run"], d["site"], d["act"]
    ix = np.arange(len(s))
    for k, f, tr, te in folds(d, neural=True):
        if k in ("tail", "site4"):
            yield k, f, tr, te
    # Each test point x activity cell held out completely. All positions and classes present in train.
    cell = (s + act) % 3
    for f in range(3):
        tr = ix[cell != f]
        te = ix[cell == f]
        assert set(zip(s[tr], act[tr])).isdisjoint(zip(s[te], act[te]))
        yield "cell", str(f), tr, te
    # Train on three recordings and hold out one of the repeated static passes.
    for v in [0, 3]:
        yield "repeat", str(v), ix[r != v], ix[r == v]


class Heads(nn.Module):
    def __init__(self, n, tcbn=False):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.acts = nn.Linear(64, 3)
        self.tcbn = None
        if tcbn:
            from deltacsi.learning.models_cascade import TypeConditionedBN

            self.tcbn = TypeConditionedBN(64, num_types=3)
        self.loc = nn.Sequential(nn.Linear(64 if tcbn else 67, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x, kind, truth=None):
        h = self.enc(x)
        logits = self.acts(h)
        pr = logits.softmax(-1)
        if kind == "soft":
            cond = pr
        elif kind == "detach":
            cond = pr.detach()
        elif kind == "hard":
            cond = F.one_hot(logits.argmax(-1), num_classes=3).float()
        elif kind in ("teacher", "gate"):
            cond = F.one_hot(truth, num_classes=3).float() if truth is not None else pr
        elif kind in ("direct", "joint", "act"):
            cond = torch.full_like(pr, 1 / 3) if self.tcbn is not None else torch.zeros_like(pr)
        else:
            raise ValueError(kind)
        if self.tcbn is not None:
            return logits, self.loc(self.tcbn(h.unsqueeze(2), cond).squeeze(2))
        return logits, self.loc(torch.cat((h, cond), 1))


def run(d, M, tr, te, seed, kind, epochs=36, tcbn=False):
    M = torch.from_numpy(M.astype(np.float32))
    X = (M - M[tr].mean(0)) / M[tr].std(0).clamp(min=1e-5)
    # Equal weight on each activity x site group.
    cells = d["act"] * 12 + d["site"]
    counts = np.bincount(cells[tr], minlength=36)
    weights = torch.tensor(
        len(tr) / (np.count_nonzero(counts) * np.maximum(1, counts[cells])), dtype=torch.float32
    )
    y = torch.tensor((d["xy"] - np.array([2, 2.5])) / [1, 1.5], dtype=torch.float32)
    cls = torch.tensor(d["act"], dtype=torch.long)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Heads(M.shape[1], tcbn=tcbn)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0001)
    for epoch in range(epochs):
        for b in torch.from_numpy(rng.permutation(tr)).split(128):
            logits, xy = model(X[b], kind, cls[b])
            w = weights[b]
            pos = ((xy - y[b]) ** 2).mean(1)
            if kind == "gate":
                pos = pos * (cls[b] > 0) * 1.5
            loss = pos * w if kind != "act" else 0
            if kind != "direct":
                loss = loss + 0.4 * F.cross_entropy(logits, cls[b], reduction="none") * w
            optim.zero_grad(set_to_none=True)
            loss.mean().backward()
            optim.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        logits, pred = model(X[te], kind)
        prob = logits.softmax(-1)[:, 0].numpy()
        xy = pred.numpy() * [1, 1.5] + [2, 2.5]
        acts = logits.numpy().argmax(1)
        distances = np.linalg.norm(xy - d["xy"][te], axis=1)
        assert np.isfinite(distances).all()
        records = row_scores(d, te, xy, acts if kind != "direct" else None)
        for row in records:
            mask = (d["run"][te] == row["run"]) & (d["site"][te] == row["site"])
            valid = mask & (prob < 0.5) if kind == "gate" else mask
            row["coverage"] = float(valid.sum() / mask.sum()) if kind != "act" else ""
            if kind in ("gate", "act"):
                row["error"] = row["hit"] = ""
            row["conditional_error"] = (
                float(distances[valid].mean()) if valid.any() and kind != "act" else ""
            )
            row["hit_and_output"] = (
                float(np.sum(valid & (distances <= 0.5)) / mask.sum()) if kind != "act" else ""
            )
    return records


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = data()
    a, u, q = build(d)
    A = reduced_amp(a).reshape(len(a), -1)
    P = circ(q).reshape(len(q), -1)
    del d["iq"], u
    for input_name in args.inputs:
        M = np.c_[A, P if input_name == "AP" else np.zeros_like(P)]
        rows = []
        for seed in args.seeds:
            tic = time.time()
            for split, fold, tr, te in splits(d):
                for mode in args.modes:
                    result = run(d, M, tr, te, seed, mode, args.epochs, args.tcbn)
                    rows.extend(
                        dict(split=split, fold=fold, method=mode, input=input_name, seed=seed, **x)
                        for x in result
                    )
            write(rows, args.prefix + "_" + input_name + ".csv")
            print(
                input_name,
                seed,
                "completed",
                len(rows),
                "rows, seconds",
                round(time.time() - tic, 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--inputs", nargs="+", default=["AP", "A"])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["direct", "joint", "soft", "detach", "hard", "teacher", "gate", "act"],
    )
    parser.add_argument("--prefix", default="heads")
    parser.add_argument("--tcbn", action="store_true")
    main(parser.parse_args())
