"""Count paired gains, losses, student error coverage and the effect of row order."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from motionlab.data.artifacts import store, write_csv, sha
from motionlab.data.feedback import augment
from .identify import identify


def measured(folder):
    row = json.loads((folder / "config.json").read_text())
    if row["data"] != sha(folder / "branches.npz"):
        raise ValueError("Changed collection")
    return row


def paired(first, second):
    one, two = map(measured, [first, second])
    for k in (
        "actor",
        "physics",
        "initial",
        "steps",
        "replicas",
        "seed",
        "register",
        "examples",
        "source",
        "block",
        "mujoco",
        "history",
        "low",
        "high",
        "hold_error",
        "continuous_limits",
    ):
        if one[k] != two[k]:
            raise ValueError("Unmatched experimental budget or source: " + k)
    if (
        set(one["measured"]) != {one["register"][0]}
        or two["measured"] != two["register"]
        or any(n <= 0 for n in two["contributions"])
    ):
        raise ValueError("Not the fixed-body and balanced mixed-body comparison")
    with np.load(first / "branches.npz", allow_pickle=False) as a, np.load(
        second / "branches.npz", allow_pickle=False
    ) as b:
        np.testing.assert_array_equal(a["sigma"], b["sigma"])
        np.testing.assert_array_equal(
            b["body"], np.repeat(np.arange(len(two["register"])), two["replicas"])
        )
        if a["X"].shape != b["X"].shape:
            raise ValueError("Different sampling periods")
    return one, two


def shuffle_check(root, branch):
    cfg = json.loads((root / "bank/config.json").read_text())
    with np.load(root / "bank/impulses.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in ("X", "Y", "B")}
    start = d["X"].shape[1]
    for dataset in (root / "visits", root / "visits-wide", branch):
        d, _ = augment(d, cfg, dataset, False, True)
    meta = measured(branch)
    n = len(meta["register"]) * meta["replicas"]
    prefix = d["X"].shape[1] - n
    reverse = np.r_[
        np.arange(prefix),
        np.arange(prefix, prefix + n).reshape(-1, meta["replicas"])[::-1].ravel(),
    ]
    other = dict(d, X=d["X"][:, reverse], Y=d["Y"][:, reverse])
    g1, a = identify(d, start, "uncertainty")
    g2, b = identify(other, start, "uncertainty")
    if a["ridge"] != b["ridge"]:
        raise ValueError("Probe order affects selected fit")
    np.testing.assert_allclose(g1, g2, atol=1.0e-9, rtol=1.0e-9)
    return float(np.abs(g1 - g2).max())


def panel(path):
    with (path / "evaluation.csv").open() as f:
        rows = list(csv.DictReader(f))
    v = {(r["split"], r["case"]): r for r in rows}
    if len(v) != len(rows):
        raise ValueError("Repeated conditions")
    return v


def compare(baseline, solo, mixed, extra):
    r = panel(baseline)
    if extra:
        origin = panel(extra)
        if set(r) & set(origin) or json.loads((extra / "summary.json").read_text())[
            "policy"
        ] != sha(baseline / "policy.pt"):
            raise ValueError("Additional cases must use the same weights and be new")
        r.update(origin)
    arms = (r, panel(solo), panel(mixed))
    if not all(set(item) == set(r) for item in arms):
        raise ValueError("Evaluation must be complete for every arm")
    out = []
    for k, row in sorted(r.items()):
        info = dict(split=k[0], case=k[1])
        for group, table in zip(("base", "solo", "mixed"), arms, strict=True):
            if any(
                row[key] != table[k][key]
                for key in (
                    "goal_mm",
                    "period_ticks",
                    "width",
                    "trained",
                    "femur",
                    "tibia",
                    "lumbar",
                )
            ):
                raise ValueError("Different physical task")
            rec = table[k]
            info.update(
                {
                    group: int(rec["atg_contact"]),
                    group + "_prefix": int(rec["uninterrupted_ticks"]),
                    group + "_peak_mm": round(float(rec["physical_prefix_peak_mm"]), 3),
                    group + "_failure": rec["first_failure"],
                }
            )
        out.append(info)
    return out


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "single", "pooled", "baseline", "solo", "mixed", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    s, m = paired(a.single, a.pooled)
    rows = compare(a.baseline, a.solo, a.mixed, a.extra)
    order = shuffle_check(a.root, a.pooled)
    a.out.mkdir(parents=True, exist_ok=False)
    write_csv(a.out / "paired.csv", rows)
    result = dict(
        budget=s["steps"] * 5,
        active=[s["active"], m["active"]],
        max_weight_error=order,
        contributions=m["contributions"],
        scores={},
    )
    for group in sorted({x["split"] for x in rows}) + ["new"]:
        part = [
            x
            for x in rows
            if (x["split"] != "train" if group == "new" else x["split"] == group)
        ]
        record = {
            name: sum(r[name] for r in part) for name in ("base", "solo", "mixed")
        }
        for first, last in (("base", "solo"), ("base", "mixed"), ("solo", "mixed")):
            dif = [x[last] - x[first] for x in part]
            record[first + "_to_" + last] = [dif.count(1), dif.count(-1)]
        result["scores"][group] = dict(cases=len(part), **record)
    store(a.out / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
