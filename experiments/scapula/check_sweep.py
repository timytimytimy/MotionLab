"""Audit Experiment 03 from its CSVs without requiring OpenSim."""

import csv
import math
import sys
from pathlib import Path

TIMES = (0.51, 0.62, 0.66, 0.72, 0.78, 0.82, 0.86, 0.90)
WEIGHTS = (16, 24, 32, 40, 45, 48, 50, 55, 60, 80)
CASES = ("vertical", "outward", "no_cone")


def read_csv(path, with_case=False):
    rows = {}
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream):
            key = int(raw["kg"]), int(raw["cap"]), float(raw["phase"])
            if with_case:
                key += (raw.pop("case"),)
            assert key not in rows
            row = {k: (float(v) if v != "" else None) for k, v in raw.items()}
            assert all(x is None or math.isfinite(x) for x in row.values())
            rows[key] = row
    return rows


def audit(folder):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rows = read_csv(folder / "sweep.csv", True)
    bundles = read_csv(folder / "sweep_bundles.csv")
    assert set(rows) == {
        (kg, cap, t, c)
        for kg in WEIGHTS
        for cap in (0, 10)
        for t in TIMES
        for c in CASES
    }
    assert set(bundles) == {
        key[:3]
        for key, r in rows.items()
        if key[-1] == "vertical" and r["feasible"] == 1
    }
    passive = {}
    for key, r in rows.items():
        _kg, cap, t, c = key
        assert (
            abs(
                r["retract"]
                - min(cap, 5 * (1 - math.cos(math.pi * min(1, (1 - t) / 0.44))))
            )
            < 1e-5
        )
        assert r["min_ceiling"] >= 0 and r["feasible"] == int(r["min_ceiling"] < 1)
        if not r["feasible"]:
            assert r["reserve_Nm"] > 0
            assert all(
                r[k] is None
                for k in ("minor_active_N", "peak_activation", "gh_N", "elbow_Nm")
            )
            continue
        assert r["reserve_Nm"] == 0 and r["gh_N"] > 0
        assert (
            r["min_ceiling"] <= r["peak_activation"] + 1e-5
            and 0 <= r["peak_activation"] <= 1
        )
        assert (
            max(
                abs(r[k])
                for k in (
                    "linear_error",
                    "accel_error",
                    "reaction_error_N",
                    "vertical_error_N",
                )
            )
            < 0.01
        )
        assert r["pose_error"] < 1e-5
        if c != "no_cone":
            assert r["angle_deg"] <= r["limit_deg"] + 0.001
        if c != "vertical":
            continue
        muscles = bundles[key[:3]]
        assert r["minor_active_N"] == muscles["PectoralisMinor_active_N"]
        acts = [v for name, v in muscles.items() if name.endswith("_a")]
        assert min(acts) >= 0 and max(acts) == r["peak_activation"] and len(acts) == 33
        for k, v in muscles.items():
            if k.endswith("_N"):
                assert v >= 0
            if k.endswith("_passive_N"):
                # A mass change cannot alter passive tension at matched poses.
                assert abs(passive.setdefault((cap, t, k), v) - v) < 0.001
    return rows, bundles


def summarize(rows):
    for c in CASES:
        for kg in WEIGHTS:
            report = []
            for cap in (10, 0):
                f = [rows[kg, cap, t, c] for t in TIMES]
                valid = sum(r["feasible"] for r in f)
                peak = (
                    f"{max(r['minor_active_N'] for r in f):.2f}"
                    if valid == len(f)
                    else "—"
                )
                report.append(
                    f"{valid:.0f}/8  {peak:>5}  {max(r['min_ceiling'] for r in f):.3f}"
                )
            print(c, kg, *report, sep="  ")


def audit_arms(folder, bundles):
    with (folder / "moment_arms.csv").open() as handle:
        arms = {
            (int(r["cap"]), float(r["phase"])): {k: float(v) for k, v in r.items()}
            for r in csv.DictReader(handle)
        }
    torques = read_csv(folder / "torque_balance.csv")
    assert set(arms) == {(cap, t) for cap in (10, 0) for t in TIMES}
    assert set(torques) == set(bundles)
    for key, row in torques.items():
        geom = arms[key[1:]]
        b = bundles[key]
        names = [k[:-2] for k in b if k.endswith("_a")]
        assert abs(geom["PectoralisMinor_mm"]) < 1e-6
        assert (
            abs(geom["pec_capacity_Nm"] - geom["pec_fd_Nm"])
            < 0.02 * geom["pec_capacity_Nm"]
        )
        active = sum(
            geom[n + "_mm"] * b[n + "_active_N"] / 1000
            for n in names
            if n.startswith("PectoralisMajor")
        )
        torque = sum(
            geom[n + "_mm"] * (b[n + "_active_N"] + b[n + "_passive_N"]) / 1000
            for n in names
        )
        assert abs(active - row["pec_active_Nm"]) < 1e-4
        assert abs(torque + row["bar_Nm"] + row["limb_Nm"]) < 1e-4
        assert abs(row["bar_arm_mm"] * key[0] * 9.81 / 2000 + row["bar_Nm"]) < 1e-4
        assert math.hypot(*(row["error_" + axis] for axis in "xyz")) < 1e-4
    return arms, torques


if __name__ == "__main__":
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "results"
    )
    result, detail = audit(root)
    print(f"{len(result)} frames, {len(detail)} unassisted vertical muscle records")
    summarize(result)
    audit_arms(root, detail)
