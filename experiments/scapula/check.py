"""Audit saved CSVs with only the Python standard library. No trend is required."""

import csv
import math
import sys
from pathlib import Path

ANGLES = [-10, 0, 5, 10, 15]
PHASES = [0.51, 0.66, 0.72, 0.78, 0.86]
CASES = ["vertical", "outward", "support", "unloaded"]
CONTROLS = ["vertical_no_cone", "unloaded_no_cone"]


def read(path, keys):
    data = {}
    with path.open(newline="") as file:
        for line in csv.DictReader(file):
            row = {
                k: (v if k in ("case", "group") else float(v)) for k, v in line.items()
            }
            key = tuple(row[k] for k in keys)
            assert key not in data, (path, key)
            assert all(
                math.isfinite(v) for k, v in row.items() if k not in ("case", "group")
            ), key
            data[key] = row
    return data


def check(root):
    poses = read(root / "poses.csv", ("retract", "phase"))
    keys = ("case", "retract", "phase")
    loads = read(root / "loads.csv", keys)
    bundles = read(root / "bundles.csv", keys)
    assert set(poses) == {(a, t) for a in ANGLES for t in PHASES}
    expected = {(c, a, t) for c in CASES for a, t in poses}
    expected.update((c, a, 0.51) for a in ANGLES for c in CONTROLS)
    assert set(bundles) == set(loads) == expected
    for (a, t), p in poses.items():
        assert abs(p["actual_offset_deg"] - a) < 0.001 and p["ik_error_mm"] < 0.1
        assert p["bar_z_m"] == 0.38
        for axis in ("bar_x_m", "bar_y_m"):
            assert p[axis] == poses[0, t][axis]
    for key, r in loads.items():
        case, a, t = key
        b = bundles[key]
        assert r["hand_down_N"] == (0 if case.startswith("unloaded") else 78.48)
        assert r["hand_in_N"] == (15.696 if case == "outward" else 0)
        assert r["bench_N"] == (39.24 if case == "support" else 0)
        assert r["acc_abs_max"] < 0.01 and r["q_drift"] < 1e-5
        assert abs(math.hypot(r["normal_N"], r["shear_norm_N"]) - r["gh_N"]) < 0.001
        if case in CASES:
            assert r["angle_deg"] <= r["limit_deg"] + 0.001
        assert (
            abs(
                r["trunk_vertical_N"]
                + r["bench_N"]
                - r["hand_down_N"]
                - loads["unloaded", a, t]["trunk_vertical_N"]
            )
            < 0.02
        )
        act = [v for k, v in b.items() if k.endswith("_a")]
        assert len(act) == 33 and min(act) >= -1e-6 and max(act) <= 1.000001
        for name, prefixes in [
            ("pec", ("PectoralisMajor",)),
            ("minor", ("PectoralisMinor",)),
            ("delt", ("DeltoideusClavicle_A",)),
            ("serr", ("SerratusAnterior",)),
            ("cuff", ("Supraspinatus", "Infraspinatus", "Subscapularis", "TeresMinor")),
        ]:
            for metric in ("mean", "active_N", "passive_N"):
                suffix = "_a" if metric == "mean" else "_" + metric
                parts = [
                    v
                    for k, v in b.items()
                    if k.startswith(prefixes) and k.endswith(suffix)
                ]
                predicted = sum(parts) / len(parts) if metric == "mean" else sum(parts)
                assert math.isclose(
                    predicted, r[name + "_" + metric], rel_tol=1e-6, abs_tol=1e-7
                ), key
    print(f"OK  {len(poses)} poses, {len(loads)} solves, 33 bundles each")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    check(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "results"
    )
