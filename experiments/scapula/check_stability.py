"""Verify the paired solves without depending on OpenSim."""

import csv
import math
from collections import Counter

from choice_paths import MASSES, RESULTS, read
from export_sweep import LABELS


def key(row):
    return tuple(row[k] for k in ("kg", "shift", "t", "retract"))


def audit_stability(grid, folder=RESULTS):
    with (folder / "bundles.csv").open() as stream:
        muscles = [
            name[:-2] for name in next(csv.reader(stream)) if name.endswith("_a")
        ]
    assert len(muscles) == len(LABELS) == 33 and muscles[23] == "PectoralisMinor"
    rows = [r for kg in MASSES for r in read(folder / f"stability_{kg}.csv")]
    assert len(rows) == 4 * len(grid)
    cols = list(rows[0])
    assert cols[-33:] == muscles and all(list(r) == cols for r in rows)
    by_key = {(key(r), r["level"]): r for r in rows}
    assert len(by_key) == len(rows)
    missing = Counter()
    for old in grid:
        seq = [by_key[key(old), l] for l in range(4)]
        limit = seq[2]["limit"]
        assert 3 < limit < 87 and seq[0]["limit"] is None
        for i, delta in enumerate([3, 0, -3], 1):
            assert abs(seq[i]["limit"] - limit - delta) < 1e-5
        last = 0
        demand = 0
        for i, r in enumerate(seq):
            assert all(v is None or math.isfinite(v) for v in r.values())
            assert r["need"] + 1e-5 >= demand
            demand = r["need"]
            if r["need"] > 1:
                missing[i] += 1
                assert all(r[k] is None for k in cols[7:])
                continue
            assert r["cost"] + 1e-5 >= last
            last = r["cost"]
            assert min(r[m] for m in muscles) >= 0 and 0 <= r["balance"] < 1e-4
            assert r["gh"] > 0 and r["shear"] >= 0
            assert abs(math.hypot(r["normal"], r["shear"]) - r["gh"]) < 1e-4
            assert (
                abs(math.degrees(math.atan2(r["shear"], r["normal"])) - r["angle"])
                < 1e-4
            )
            if i:
                assert r["angle"] <= r["limit"] + 0.001
        for i, field in [(0, "no_cone"), (2, "base")]:
            for new, previous, tol in [
                ("gh", "gh_N", 0.01),
                ("cost", "cost", 1e-5),
                ("major", "pec_Nm", 0.001),
                ("PectoralisMinor", "pm_N", 0.01),
            ]:
                assert abs(seq[i][new] - old[field + "_" + previous]) < tol
    print(f"{len(rows)} paired solves, infeasible per level: {dict(missing)}")
    return cols, rows


if __name__ == "__main__":
    audit_stability(read(RESULTS / "choice_grid.csv"))
