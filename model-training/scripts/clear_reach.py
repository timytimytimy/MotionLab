"""Geometric feasibility, never a loaded or collision-free certificate."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from side_check import correct
from stance_reach import bounds, reference, solve
from trunk_frames import variant


def pairs(m):
    def group(parts):
        return [
            i
            for i in range(m.ngeom)
            if m.geom_contype[i] and m.body(m.geom_bodyid[i]).name[:-2] in parts
        ]

    arms = group(["radius", "ulna"])
    thighs = group(["femur"])
    if len(arms) != 8 or len(thighs) != 4:
        raise ValueError("revisit collision inventory")
    targets = [(a, b) for a in arms for b in thighs]

    def distance(model, d):
        mj.mj_fwdPosition(model, d)
        return [mj.mj_geomDistance(model, d, i, j, 1.0, None) for i, j in targets]

    return distance


def scan(folder, record=None, chart=False, straight_target=False):
    m = variant(folder, shaft=True)
    correct(m)
    if chart:
        from lumbar_chart import restore_chart

        restore_chart(m, folder)
    distance = pairs(m)
    values = {}

    def watch(m, d, h):
        values[h] = min(distance(m, d)) * 1000
        if record:
            record(m, d, h)

    for r in solve(
        m,
        stance=True,
        avoid=True,
        domain=bounds(m, reference(folder / "lumbar.osim")),
        shared=True,
        heights=np.linspace(0.225, 0.325, 11),
        separation=distance,
        straight_target=straight_target,
        record=watch,
    ):
        yield dict(pair_min_mm=values[r["height_m"]], **r)


if __name__ == "__main__":
    for r in scan(
        Path(sys.argv[1]),
        chart="chart" in sys.argv,
        straight_target="straight" in sys.argv,
    ):
        print(json.dumps(r), flush=True)
