"""Boundary checks for the public examples and study protocol."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from deltacsi.bench import DEMO_RX, DEMO_TX, read_bench

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.ablation.holdout import dataset  # noqa: E402
from research.ablation.protocol import plan  # noqa: E402


def test_bench_example_and_validation(tmp_path):
    tx, names = read_bench(ROOT / "research" / "repro" / "bench.example.json")
    assert tx == DEMO_TX and tuple(names) == DEMO_RX and tuple(names.values()) == tuple("ABC")
    path = tmp_path / "bench.json"
    for conf in [
        dict(tx=tx, rx=[tx.lower()]),
        dict(tx=tx, rx=["unknown"]),
        dict(tx=tx, rx=DEMO_RX, names={sn: "A" for sn in DEMO_RX}),
        dict(tx=tx, rx=DEMO_RX, names={DEMO_RX[0]: "../unsafe"}),
    ]:
        path.write_text(json.dumps(conf), encoding="utf-8")
        with pytest.raises(ValueError):
            read_bench(path)


def test_balanced_schedule(tmp_path):
    dest = tmp_path / "schedule.csv"
    plan(dest)
    with pytest.raises(FileExistsError):
        plan(dest)
    with dest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["试次ID"] for r in rows}) == 252
    assert Counter(r["是否有人"] for r in rows) == {"1": 216, "0": 36}
    assert all(not r["x"] and not r["y"] for r in rows if r["是否有人"] == "0")
    for start in range(0, len(rows), 7):
        assert sorted(Counter(r["状态"] for r in rows[start : start + 7]).values()) == [1, 2, 2, 2]


def test_occupied_zero_and_split_guard(tmp_path):
    train, test = tmp_path / "dev", tmp_path / "val"
    for folder in (train, test):
        folder.mkdir()
        np.save(folder / "huge_label.npy", np.array([[1, 2, 0], [2, 1, 1], [3, 4, 2]]))
        np.save(folder / "huge_data.npy", np.zeros((3, 3, 64, 484), dtype=np.int8))
    with pytest.raises(ValueError, match="distinct"):
        dataset([train], [train])
    with pytest.raises(ValueError, match="identical"):
        dataset([train], [test])
    np.save(test / "huge_data.npy", np.ones((3, 3, 64, 484), dtype=np.int8))
    d, tr, te = dataset([train], [test])
    assert d["act"][te].tolist() == [0, 1, 2]
    assert d["xy"][te][0].tolist() == [1, 2]
    assert not set(d["run"][tr]) & set(d["run"][te])
    np.save(test / "huge_label.npy", np.zeros((3, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="occupied"):
        dataset([train], [test])
