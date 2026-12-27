"""Aggregate held-out groups first. Seed range is a sensitivity check, not a population CI."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from design import write


def read(f):
    with Path(f).open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def group(rows, fields):
    g = defaultdict(list)
    for row in rows:
        g[tuple(row[x] for x in fields)].append(row)
    return g


def avg(rows, name):
    a = [float(r[name]) for r in rows if r.get(name, "") != ""]
    return float(np.mean(a)) if a else None


def per_class(rows, name):
    # static repeats 0 and 3 are given the weight of one class together.
    v = []
    for run_ids in (("0", "3"), ("1",), ("2",)):
        cur = [r for r in rows if r["run"] in run_ids]
        if cur:
            val = avg(cur, name)
            if val is not None:
                v.append(val)
    return float(np.mean(v)) if v else None


def collect():
    phase = []
    for pat in ["classic.csv", "cnn[0-9]*.csv", "cascade[0-9]*.csv", "rx[0-9]*.csv"]:
        for f in sorted(Path(".").glob(pat)):
            phase.extend(read(f))
    heads = []
    for f in sorted(Path(".").glob("heads_*.csv")):
        heads.extend(read(f))
    tcbn = []
    for f in sorted(Path(".").glob("tcbn*_AP.csv")):
        tcbn.extend(read(f))
    out = []
    for case, rows in [("phase", phase), ("heads", heads), ("tcbn", tcbn)]:
        for (model, split, inp, seed), values in group(
            rows, ("method", "split", "input", "seed")
        ).items():
            expected = 24 if split in ("static", "motion", "repeat") or model == "Cascade" else 48
            if len(values) != expected:
                raise ValueError(f"missing or duplicate results: {case} {model} {split} {inp} {seed}")
            assert len(group(values, ["run", "site"])) == expected
            stat = [r for r in values if r["run"] in ("0", "3")]
            dyn = [r for r in values if r["run"] in ("1", "2")]
            out.append(
                dict(
                    case=case,
                    model=model,
                    split=split,
                    input=inp,
                    seed=int(seed),
                    n=sum(int(r["n"]) for r in values),
                    error=per_class(values, "error"),
                    static_err=avg(stat, "error"),
                    dynamic_err=avg(dyn, "error"),
                    acc=per_class(values, "acc"),
                    dynamic_acc=avg(dyn, "acc"),
                    static_acc=avg(stat, "acc"),
                    hit=per_class(values, "hit"),
                    cover=per_class(values, "coverage"),
                    static_cover=avg(stat, "coverage"),
                    dynamic_cover=avg(dyn, "coverage"),
                    exposed_hit=per_class(values, "hit_and_output"),
                    dynamic_conditional=avg(dyn, "conditional_error"),
                )
            )
    write(out, "by_seed.csv")
    g = group(out, ("case", "model", "split", "input"))
    summary = []
    for (case, method, split, inp), v in g.items():
        summary.append(
            dict(
                case=case,
                model=method,
                split=split,
                input=inp,
                seeds=len(v),
                n=v[0]["n"],
                **{
                    k: float(np.mean([x[k] for x in v])) if v[0][k] is not None else None
                    for k in list(v[0])[6:]
                },
            )
        )
    write(summary, "mean.csv")
    data = dict(summary=summary, by_seed=out)
    for k in ["phase_quality", "rotation"]:
        if not Path(k + ".csv").is_file():
            continue
        rows = read(k + ".csv")
        if k == "phase_quality":
            data[k] = {
                n: float(np.median([float(x[n]) for x in rows]))
                for n in rows[0]
                if n not in ("run", "site")
            }
        else:
            data[k] = {}
            for (split,), v in group(rows, ("split",)).items():
                trial = [avg(x, "error") for x in group(v, ["trial"]).values()]
                data[k][split] = [float(trial[0]), *np.percentile(trial[1:], [10, 50, 90]).tolist()]
    Path("stats.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False))
    for row in summary:
        if row["model"] in ("CNN", "Cascade", "joint", "soft", "direct", "teacher", "gate") and row[
            "split"
        ] in ("tail", "site4", "motion", "static"):
            print(
                row["case"],
                row["model"],
                row["split"],
                row["input"],
                "error",
                row["error"],
                "cover",
                row["cover"],
            )
    return data


if __name__ == "__main__":
    collect()
