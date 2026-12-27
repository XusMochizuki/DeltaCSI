"""Balanced exploratory run sheet. No access to a device or transmitter."""

import csv
import random
from collections import Counter
from pathlib import Path


def plan(out):
    rnd = random.Random(20261227)
    rows = []
    for session in range(1, 7):
        day = (session + 1) // 2
        # Each day uses both subjects, changing which subject goes first.
        person = "AB"[(session - 1 + (day - 1)) % 2]
        positions = [(x, y) for x in range(1, 4) for y in range(1, 5)]
        by = {a: rnd.sample(positions, 12) for a in range(3)}
        order = []
        for block in range(6):
            chunk = [(a, *p) for a in (0, 1, 2) for p in by[a][2 * block : 2 * block + 2]]
            chunk.append((-1, None, None))
            for attempt in range(10000):
                rnd.shuffle(chunk)
                merged = order + chunk
                if any(x[1:] == y[1:] for x, y in zip(merged, merged[1:])):
                    continue
                if any(x[0] == y[0] == z[0] for x, y, z in zip(merged, merged[1:], merged[2:])):
                    continue
                break
            else:
                raise RuntimeError("shuffle failed")
            order += chunk
        assert len(order) == 42
        assert all(
            Counter((a, x, y) for a, x, y in order)[a, x, y] == 1
            for a in (0, 1, 2)
            for x, y in positions
        )
        assert sum(a < 0 for a, x, y in order) == 6
        for no, (act, x, y) in enumerate(order, 1):
            rows.append(
                [
                    day,
                    session,
                    "开发" if day == 1 else ("验证" if day == 2 else "封存测试"),
                    no,
                    f"D{day}_B{session:02d}_T{no:02d}",
                    person if act >= 0 else "",
                    int(act >= 0),
                    {0: "有人静止", 1: "小动作", 2: "大动作", -1: "空场"}[act],
                    x,
                    y,
                    10,
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
    assert Counter((r[0], r[5]) for r in rows if r[6]) == {(d, p): 36 for d in range(1, 4) for p in "AB"}
    with Path(out).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "天",
                "冷启动编号",
                "用途",
                "轮内顺序",
                "试次ID",
                "人员代号",
                "是否有人",
                "状态",
                "x",
                "y",
                "有效秒数",
                "参考校准编号",
                "原始文件",
                "有效性",
                "重做试次ID",
                "备注",
            ]
        )
        w.writerows(rows)
    print(len(rows), "trials", sum(r[6] for r in rows), "occupied")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    plan(out)
