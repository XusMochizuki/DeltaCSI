"""Run the four-recording ablation design. Use --demo for an entirely synthetic input."""

import argparse
import json
import os
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np  # noqa: E402

from deltacsi.recordings import DTYPES  # noqa: E402
from deltacsi.windows import POSITIONS  # noqa: E402


def demo(root):
    """Emit DeltaAX 500-byte records with known position, motion and receiver effects."""
    rng = np.random.default_rng(2026)
    tones = np.linspace(-1, 1, 242)[None, :]
    count = 7 * 64
    t = np.arange(count)[:, None]
    for group, activity in enumerate([0, 1, 2, 0]):
        folder = root / f"run{group}"
        folder.mkdir(parents=True)
        for rx, name in enumerate("abc"):
            with (folder / f"{name}.bin").open("xb") as stream:
                for site, (key, (x, y)) in enumerate(POSITIONS.items()):
                    seq = group * 10000 + site * count + np.arange(count)
                    raw = np.zeros(count, dtype=DTYPES["delta500"])
                    raw["seq"] = seq
                    raw["label"] = key
                    raw["ts_us"] = seq * 10000 + rx * 90
                    raw["rssi"] = -36 - rx * 2
                    raw["channel"] = 1
                    raw["agc"] = 24 + rx
                    raw["fft_gain"] = 20
                    motion = activity * np.sin(t / 7 + rx)
                    amp = 24 + 4 * x + 3 * rx + 5 * np.cos(y * tones + rx) + motion
                    # Common rotation plus RX-dependent constant and frequency offsets.
                    phase = (
                        0.18 * t
                        + 0.12 * rx * y
                        + 0.22 * x * tones * (1 + rx)
                        + 0.04 * motion
                        + 0.15 * group * rx
                    )
                    z = amp * np.exp(1j * phase)
                    pairs = np.stack((z.imag, z.real), axis=-1) + rng.normal(0, 1.2, (count, 242, 2))
                    raw["iq"] = np.rint(pairs).clip(-128, 127).astype("i1")
                    raw.tofile(stream)


def study(args):
    import cascade
    import classic
    import heads
    import paired
    import physics
    import prepare
    import summarize
    from design import data

    out = args.out.resolve()
    raw = out / "synthetic" if args.demo else args.legacy.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = [11, 23, 37, 53, 71] if args.full else [11]
    config = dict(
        synthetic=args.demo,
        full=args.full,
        seeds=seeds,
        cnn_epochs=24 if args.full else 2,
        heads_epochs=36 if args.full else 2,
        cascade_epochs=20 if args.full else 2,
        schema="occupied only: stationary, small, large, stationary",
    )
    (out / "experiment.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.demo:
        print("SYNTHETIC DATA — software check only.")
        demo(raw)
    prepare.build(raw, out)
    # Persist every table in a fresh directory. No checkpoint or external download is needed.
    with chdir(out):
        classic.main()
        physics.physics(data())
        for seed in seeds:
            paired.run(seed, config["cnn_epochs"], f"cnn{seed}.csv")
            if args.full:
                paired.run(
                    seed, config["cnn_epochs"], f"rx{seed}.csv", controls=["rx1", "rx2", "rx3", "rx13"]
                )
        modes = ["direct", "joint", "soft", "teacher", "gate"]
        if args.full:
            modes.extend(["detach", "hard", "act"])
        for tcbn in [False, True] if args.full else [True]:
            heads.main(
                SimpleNamespace(
                    seeds=seeds,
                    epochs=config["heads_epochs"],
                    inputs=["AP"] if tcbn else ["A", "AP"],
                    modes=modes,
                    tcbn=tcbn,
                    prefix="tcbn" if tcbn else "heads",
                )
            )
        cascade.run(
            SimpleNamespace(
                seeds=seeds,
                epochs=config["cascade_epochs"],
                controls=["A", "AP", "A_shuffle"],
                only=["tail", "motion"],
                prefix="cascade",
            )
        )
        summarize.collect()
    print("Results:", out / "mean.csv")
    if args.demo:
        print("Synthetic results are not real localization measurements.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--demo", action="store_true", help="generate twelve local synthetic files")
    inp.add_argument(
        "--legacy", type=Path, help="folder containing run0 through run3, each with a.bin b.bin c.bin"
    )
    p.add_argument("--out", type=Path, required=True, help="new experiment directory")
    p.add_argument(
        "--full", action="store_true", help="five seeds, full epochs and additional controls on CPU"
    )
    study(p.parse_args())
