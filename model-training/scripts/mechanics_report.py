"""Aggregate named probes. Blank reference columns are intentionally unpaired."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(file):
    with open(file) as f:
        return list(map(json.loads, f))


def csvout(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split())
        for row in rows:
            writer.writerow([f"{v:.8g}" if isinstance(v, float) else v for v in row])


def save(path, rows):
    with path.open("w") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=f)


def run(folder, out):
    out.mkdir(exist_ok=True, parents=True)

    def data(name):
        return load(folder / name)

    internal = defaultdict(list)
    for r in data("internal7"):
        internal[r["name"]].append(r)
    if len(internal) != 416:
        raise ValueError("host")
    norm = defaultdict(list)
    for n, lx, v, y, z, length in data("generic7"):
        if length > 0:
            norm[n].append(abs(y - z))
    cross = defaultdict(list)
    metrics = {}
    for group in ("arm", "leg", "torso", "fix"):
        rows = data(group + ".r7")
        port = {}
        if group in ("arm", "leg", "fix"):
            port = {
                (v[0], v[1], v[2]): v[4]
                for v in data(("leg" if group == "fix" else group) + ".port")
            }
        pairs = []
        for x in rows:
            n, p = x["name"], x["p"]
            f, b = x["F"]
            u, w = x["scale"]
            direct = b[0] is not None
            if not direct and port:
                b = [port[n, p, v] for v in (-0.1, 0.0, 0.1)]
            fv = None
            if b[0] is not None and b[1] > 0 and f[1] > 0:
                fv = max(abs(f[i] / f[1] - b[i] / b[1]) for i in [0, 2])
            row = [
                abs(f[1] / u - b[1] / w),
                fv,
                1000 * x["arm_error"],
                x["torque_error"],
                abs(f[1] - b[1]),
                1000 * abs(x["L"][0] - x["L"][1]),
            ]
            pairs.append(row)
            if group != "fix":
                cross[n].append([p, x["donor"], group, direct, *row])
        metrics[group] = [
            dict(count=len(vals), median=np.median(vals), p90=np.percentile(vals, 90))
            for c in zip(*pairs)
            if (vals := [z for z in c if z is not None])
        ]
    if len(cross) != 344:
        raise ValueError("pairing")
    inventory = []
    for n, rs in internal.items():
        subset = cross.get(n, [])
        if sorted(r["p"] for r in rs) != list(range(5)) or (
            subset and sorted(x[0] for x in subset) != list(range(5))
        ):
            raise ValueError(n)
        peak = max(rs, key=lambda r: abs(r["Nm"]))
        row = [
            n,
            peak["axis"],
            peak["p"],
            peak["Nm"],
            max(r["active"] for r in rs),
            max(r["fd_err"] for r in rs),
            max(r["force_err"] for r in rs),
            len(norm[n]),
            max(norm[n]),
        ]
        if subset:
            ref = subset[0][1]
            kind = subset[0][2]
            if n.endswith("_left"):
                kind += "-mirror"
            if ref.startswith(("FDS", "FDP", "EDC")) or ref in [
                "EDM",
                "EIP",
                "EPL",
                "EPB",
                "FPL",
                "APL",
            ]:
                kind += "-rigidHand"
            row.extend([ref, kind, sum(v[3] for v in subset)])
            for col in list(zip(*subset))[4:]:
                valid = [x for x in col if x is not None]
                row.append(np.mean(valid) if valid else None)
        else:
            row.extend([None, "host-only", 0] + [None] * 6)
        inventory.append(row)
    csvout(
        out / "channels.csv",
        "name peak_axis pose active_Nm max_active_N fd_m force_err_N generic_n generic_peak donor group direct_speed_n mean_dFL mean_dFV mean_max_arm_mm mean_max_Nm mean_force_N mean_length_mm",
        inventory,
    )
    for group in ["arm", "leg"]:
        rows = data(("leg" if group == "fix" else group) + ".port")
        if len(rows) != {"arm": 1500, "leg": 1200}[group]:
            raise ValueError(group)
        metrics[group + "_port"] = {}
        for speed in [-0.1, 0, 0.1]:
            a = [r for r in rows if r[2] == speed]
            arr = np.array([v[4:] for v in a])
            metrics[group + "_port"][speed] = dict(
                n=len(a),
                mae=(abs(arr[:, 1:4] - arr[:, :1]) / arr[:, 5:6]).mean(0).tolist(),
                check_N=max(abs(x[3] - x[4]) for x in a if x[3] is not None),
            )
    (out / "stats.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    save(out / "frames.jsonl", data("knee7"))
    save(out / "paths.jsonl", data("ab7"))
    save(out / "reach.jsonl", data("common7"))
    save(out / "grip.jsonl", data("l.w7") + data("r.w7"))
    reg = data("reg7")
    if len(reg) != 1006:
        raise ValueError("regression")
    csvout(
        out / "holdout.csv",
        "name hip knee expected predicted",
        ([x[0], x[1], x[2], x[4], x[7]] for x in reg[:1000]),
    )
    trials = []
    for label, results in [("geometry", reg[1000:]), ("active", data("active7"))]:
        if {(r["kg"], r["ms"]) for r in results} != {
            (kg, ms) for kg in [0, 5, 40] for ms in [1, 2]
        }:
            raise ValueError(label)
        for r in results:
            if not (r["kg"] == 40 and r["ms"] == 2):
                r.pop("trace", None)
            trials.append(dict(variant=label, **r))
    save(out / "stance.jsonl", trials)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
