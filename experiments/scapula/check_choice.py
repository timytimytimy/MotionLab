"""Numerical and design checks. No assertion on the scientific hypothesis."""

import itertools
import math

from choice_paths import CAPS, MASSES, PHASES, RESULTS, SHIFTS, paths, read


def audit(folder=RESULTS):
    grid = read(folder / "choice_grid.csv")
    labels = ("kg", "shift", "t", "retract")
    key = {tuple(row[n] for n in labels): row for row in grid}
    assert len(grid) == len(key) == 648
    assert set(key) == set(
        itertools.product(MASSES, SHIFTS, PHASES, [i * 2.5 for i in range(-4, 5)])
    )
    arms = read(folder / "choice_arms.csv")
    assert len(arms) == 216
    capacity = {}
    for a in arms:
        terms = [
            n[:-3] for n in a if n.startswith("PectoralisMajor") and n.endswith("_mm")
        ]
        assert len(terms) == 3 and a["max_difference_mm"] < 1
        capacity[a["shift"], a["t"], a["retract"]] = sum(
            a[n + "_mm"] * a[n + "_active_limit_N"] / 1000 for n in terms
        )
    matched = 0
    for (kg, shift, t, retract), row in key.items():
        assert abs(capacity[shift, t, retract] - row["capacity"]) < 1e-5
        ref = key[kg, shift, t, 10]
        assert row["lateral"] == 0 and row["bar_z"] == 0.38
        for k in ("bar_x", "bar_y", "bar_z"):
            assert row[k] == key[16, 0, t, 0][k]
        assert row["ref_capacity"] == ref["capacity"]
        assert row["target_Nm"] == ref["base_pec_Nm"]
        for k, v in row.items():
            if v is None:
                assert k.startswith("matched_") and row["matched_cost"] is None
                continue
            assert math.isfinite(v)
            if k.endswith(("balance", "acc_error", "reaction_error")):
                assert 0 <= v < 1e-4
            if k.endswith("shoulder_Nm"):
                assert v == 0
            if k.endswith(("_pm_N", "_cost", "_assist_Nm")):
                assert v >= 0
        if row["matched_cost"] is not None:
            matched += 1
            assert abs(row["matched_pec_Nm"] - row["target_Nm"]) < 1e-5
            assert row["matched_cost"] + 1e-5 >= row["base_cost"]
        assert row["base_cost"] + 1e-5 >= row["no_cone_cost"]
        if retract == 10:
            assert row["base_restored_assist_Nm"] == 0
            assert abs(row["base_pm_N"] - row["matched_pm_N"]) < 0.05
    chosen = read(folder / "choice_paths.csv")
    assert chosen == paths(grid)
    for kg in MASSES:
        last = 0
        for cap in CAPS:
            seq = [x for x in chosen if x["kg"] == kg and x["cap"] == cap]
            assert tuple(x["t"] for x in seq) == PHASES
            assert all(x["retract"] <= cap for x in seq)
            for a, b in itertools.pairwise(seq):
                assert (
                    abs(a["retract"] - b["retract"]) <= 2.5
                    and abs(a["shift"] - b["shift"]) <= 5
                )
            cost = sum(x["base_cost"] for x in seq)
            assert cost >= last - 1e-6
            last = cost
    print(
        f"{len(grid)} poses, {matched} feasible matches, {len(chosen)} selected frames"
    )
    return grid, chosen


if __name__ == "__main__":
    audit()
