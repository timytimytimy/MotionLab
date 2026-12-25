"""Aggregate CPU 11 diagnostics; raw logs remain in the replay directory."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def report(root, dest):
    dest.mkdir(exist_ok=True, parents=True)

    def read(name, n):
        rows = list(map(json.loads, (root / name).read_text().splitlines()))
        if len(rows) != n:
            raise ValueError((name, len(rows), n))
        return rows

    def save(name, rows):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, keys, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                        if isinstance(v, (list, dict))
                        else round(v, 12)
                        if isinstance(v, float) and abs(v) > 1e-6
                        else v
                        for k, v in row.items()
                    }
                )

    save("envelope", read("env11", 22))
    save("body", read("body11b", 42))
    save("reach", read("ik11", 11))
    save("wraps", read("wrap11", 98))
    stats = []
    worst = {}
    for a in ("0.1", "0.3", "0.7"):
        rows = read(a + ".f11", 320)
        for h in (2, 1, 0.5, 0.25):
            v = [x for x in rows if x["step_ms"] == h]
            if len(set(r["name"] for r in v)) != 80:
                raise ValueError("coverage")
            stats.append(
                dict(
                    alpha=a,
                    step_ms=h,
                    mean_rms_N=np.mean([x["rms_N"] for x in v]),
                    peak_N=max(x["peak_N"] for x in v),
                    peak_over_fmax=max(x["peak_over_fmax"] for x in v),
                    worst=max(v, key=lambda x: x["peak_N"])["name"],
                )
            )
            for x in v:
                w = worst.setdefault(x["name"], dict(name=x["name"]))
                key = "peak_N_" + str(h) + "ms"
                w[key] = max(w.get(key, 0), x["peak_N"])
    save("motion", stats)
    save("fibers", list(worst.values()))
    trials = []
    wrench = []
    contacts = []
    for s in "rl":
        for suffix, n in [("w11", 21), ("d11", 9), ("c11", 12), ("fb11", 6)]:
            for r in read(s + "." + suffix, n):
                if r["side"] != s:
                    raise ValueError(s)
                keys = [
                    "side",
                    "kg",
                    "step_ms",
                    "mode",
                    "release",
                    "first_unload_ms",
                    "min_tail_plate_mm",
                    "mean_hand_N",
                    "max_ground_N",
                    "plate_depth_mm",
                    "peak_contact_mm",
                    "max_loaded_gap_mm",
                    "max_balance_error_N",
                    "rule",
                    "offset_mm",
                    "peak_tilt",
                    "peak_reaction_Nm",
                    "limit_deg",
                ]
                trials.append(dict(run=suffix, **{k: r[k] for k in keys if k in r}))
                if suffix == "d11" and r["step_ms"] == 1:
                    for x in r["telemetry"]:
                        if x["t"] % 50 == 0:
                            contacts.append(
                                dict(side=s, kg=r["kg"], release=r["release"], **x)
                            )
        for r in read(s + ".g11", 200):
            if r["full"] > r["redistributed"] + 1e-5:
                raise ValueError("budget")
            if r["full"] > r["balanced"] + 1e-5 or r["balanced"] > r["upper"] + 1e-5:
                raise ValueError("capacity")
            if r["t"] % 100 == 0 or r["t"] in (460, 740):
                wrench.append(r)
    save("trials", trials)
    save("contacts", contacts)
    save("wrench", wrench)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
