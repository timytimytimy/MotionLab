"""Derived audit evidence. Keep unrounded local runs and donor data outside git."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def rows(name, count):
        a = list(map(json.loads, (root / name).read_text().splitlines()))
        if len(a) != count:
            raise ValueError((name, len(a)))
        return a

    def write(name, data):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(data)

    def compact(x):
        return float(f"{x:.8g}")

    data = json.loads((root / "fiber9").read_text())
    channels = data.pop("channels")
    if len(set(r["name"] for r in channels)) != 416:
        raise ValueError("channels")
    write(
        "fibers.csv",
        [
            {k: compact(v) if isinstance(v, float) else v for k, v in x.items()}
            for x in channels
        ],
    )
    paired = rows("compare9b", 1720)
    results = []
    for n in sorted(set(x["name"] for x in paired)):
        a = [x for x in paired if x["name"] == n]
        if sorted(x["p"] for x in a) != list(range(5)):
            raise ValueError(n)
        L = 1000 * np.array([x["length"] for x in a])
        err = 1000 * np.array([x["error"] for x in a])
        row = dict(channel=n, group=a[0]["group"])
        for j, k in enumerate(["host", "straight", "dn", "transplant"]):
            ok = j < 3 or row["group"] == "leg"
            row[k + "_L_mm"] = (
                compact(np.mean(abs(L[:, [0, 1, 2, 5][j]] - L[:, 4 if j == 2 else 3])))
                if ok
                else ""
            )
            row[k + "_arm_mm"] = compact(np.mean(err[:, j])) if ok else ""
        results.append(row)
    write("paired.csv", results)
    data["sweeps"] = json.loads((root / "sweep9").read_text())
    chart = rows("chart9", 489)
    data["spine"] = {}
    for mode in ["host", "chart", "pivots"]:
        v = np.array([r["errors"] for r in chart if r["mode"] == mode])
        if v.shape != (163, 5, 2):
            raise ValueError(mode)
        data["spine"][mode] = dict(
            peak_mm_deg=v.max(axis=0).tolist(), mean_mm_deg=v.mean(axis=0).tolist()
        )
    st = []
    for mode in ("chart", "chart_abs", "chart_work"):
        for r in rows(mode + ".s9", 6):
            r.pop("trace")
            st.append(r)
    data["stance"] = st
    write("grip.csv", rows("l.g9", 8) + rows("r.g9", 8))

    def summary(a):
        names = [
            "peak_contact_mm",
            "peak_grip_mm",
            "peak_foot_mm",
            "shin_gap_mm",
            "max_range_excess",
            "donor_min_mm",
            "gap_mm",
            "pair_min_mm",
        ]
        return {
            k: [min(v[k] for v in a), max(v[k] for v in a)] for k in names if k in a[0]
        }

    data["reach"] = {}
    for k in ["reach8", "clear9", "newclear9"]:
        a = rows(k, 11)
        data["reach"][k] = dict(solved=sum(x["success"] for x in a), **summary(a))
    a = rows("replay9", 402)
    for u in (False, True):
        data["reach"]["linear_" + str(u)] = summary([x for x in a if x["updated"] == u])
    final = rows("refine9", 201)
    data["reach"]["projected"] = dict(
        solved=sum(x["success"] for x in final), **summary(final)
    )
    fields = [
        "height_m",
        "gap_mm",
        "shin_gap_mm",
        "peak_grip_mm",
        "peak_foot_mm",
        "peak_contact_mm",
        "max_range_excess",
        "donor_min_mm",
    ]
    write(
        "reach.csv",
        [
            dict(
                **{k: compact(r[k]) for k in fields},
                elbow_deg=compact(np.rad2deg(r["pose"][9])),
            )
            for r in final
        ],
    )
    (out / "checks.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
