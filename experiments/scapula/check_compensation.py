"""Independent CSV checks for Experiment 02, without an OpenSim install."""

import math
import sys
from pathlib import Path

from check import read

PHASES = (0.51, 0.62, 0.66, 0.72, 0.78, 0.82, 0.86, 0.90)
ALL = ("A", "B", "C", "D", "E", "B0", "C75", "D75", "E10", "BC", "BD", "BE")
REPEATS = ("A", "B", "C", "D", "E", "BD")


def check(root):
    poses = read(root / "tracks.csv", ("cap_deg", "phase"))
    rows = read(root / "compensation.csv", ("case", "group", "phase"))
    assert set(poses) == {(cap, t) for cap in (0, 3, 10) for t in PHASES}
    experiments = {"vertical": ALL, "vertical_no_cone": REPEATS, "outward": REPEATS}
    assert set(rows) == {
        (c, g, t) for c, groups in experiments.items() for g in groups for t in PHASES
    }
    for (cap, t), p in poses.items():
        requested = 5 * (1 - math.cos(math.pi * min(1, (1 - t) / 0.44)))
        assert abs(requested - p["requested_deg"]) < 1e-5
        assert abs(p["actual_offset_deg"] - min(cap, requested)) < 0.001
        assert p["ik_error_mm"] < 0.1 and p["bar_z_m"] == 0.38
        for axis in ("bar_x_m", "bar_y_m"):
            assert p[axis] == poses[0, t][axis]
    for key, r in rows.items():
        case, group, t = key
        cap = 0 if group == "B0" else 3 if group.startswith("B") else 10
        assert r["cap_deg"] == cap and r["retract"] == poses[cap, t]["retract"]
        assert r["retractor_capacity"] == {"C": 0.5, "BC": 0.5, "C75": 0.75}.get(
            group, 1
        )
        assert r["serratus_capacity"] == {"D": 0.5, "BD": 0.5, "D75": 0.75}.get(
            group, 1
        )
        assert r["pm_shift"] == {"E": 0.05, "E10": 0.10, "BE": 0.05}.get(group, 0)
        assert r["hand_down_N"] == 78.48 and r["bench_N"] == 0 and r["mass_kg"] == 16
        assert r["hand_in_N"] == (15.696 if case == "outward" else 0)
        assert (
            abs(r["trunk_vertical_N"] - rows["vertical", "A", t]["trunk_vertical_N"])
            < 0.02
        )
        assert r["acc_abs_max"] < 0.01 and r["q_drift"] < 1e-5
        assert abs(math.hypot(r["normal_N"], r["shear_norm_N"]) - r["gh_N"]) < 0.001
        if case != "vertical_no_cone":
            assert r["angle_deg"] <= r["limit_deg"] + 0.001
        for k, v in r.items():
            if k.endswith("_mean"):
                assert -1e-6 <= v <= 1.000001
            if k.endswith(("_passive_N", "_active_N")):
                assert v >= -1e-6
            # At identical geometry an active strength change must preserve passive force.
            if k.endswith("_passive_N"):
                reference = {0: "B0", 3: "B", 10: "A"}[cap]
                if k == "minor_passive_N" and r["pm_shift"]:
                    reference = group
                assert abs(v - rows["vertical", reference, t][k]) < 0.001, key
        if poses[cap, t]["requested_deg"] < 3 and group in ("B", "BD", "BE", "BC"):
            # Outside the capped region the same parameterization should match.
            match = rows[case, {"B": "A", "BD": "D", "BE": "E", "BC": "C"}[group], t]
            for field in ("minor_active_N", "minor_passive_N", "gh_N", "serr_active_N"):
                # The same geometry reached through different pose histories can
                # leave small residuals. For ~1 kN reactions check 0.01% relative
                # agreement. Keep a strict absolute threshold for muscle forces.
                rel = 1e-4 if field == "gh_N" else 0
                assert math.isclose(
                    r[field], match[field], abs_tol=0.01, rel_tol=rel
                ), (key, field)
    print(f"OK  {len(poses)} poses, {len(rows)} matched solves")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    check(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "results"
    )
