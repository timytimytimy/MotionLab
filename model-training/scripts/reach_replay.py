"""Interpolate for geometry checks. Optional refinement reprojects each sampled pose."""

import json
import sys
from pathlib import Path

import numpy as np
from clear_reach import bounds, correct, pairs, reference, solve, variant
from lumbar_chart import restore_chart


def frames(
    folder, log, updated, count=201, record=None, refine=False, straight_target=False
):
    rows = list(map(json.loads, log.read_text().splitlines()))
    if len(rows) not in (11, 201):
        raise ValueError("expected eleven IK knots or 201 projections")
    poses = np.array([v["pose"] for v in rows])
    heights = np.array([v["height_m"] for v in rows])
    if not np.all(np.diff(heights) > 0):
        raise ValueError("height order")
    z = np.linspace(heights[0], heights[-1], count)
    m = variant(folder, shaft=True)
    if updated:
        correct(m)
        factors = restore_chart(m, folder)
    dist = pairs(m)
    info = {}

    def watch(m, d, h):
        info["gap_mm"] = 1000 * min(dist(m, d))
        if updated:
            info["flexion_input"] = (
                d.joint("flex_extension").qpos[0] / factors["flex_extension"]
            )
        if record:
            record(m, d, h, info["gap_mm"])

    for row in solve(
        m,
        stance=True,
        avoid=True,
        domain=bounds(m, reference(folder / "lumbar.osim")),
        heights=z,
        straight_target=straight_target,
        record=watch,
        separation=dist if refine else None,
        reproject=refine,
        replay=np.array([np.interp(z, heights, x) for x in poses.T]).T,
    ):
        if not refine:
            row.pop("pose")
            row.pop("success")
        yield dict(row, **info)


if __name__ == "__main__":
    folder, logs = map(Path, sys.argv[1:3])
    straight = "straight" in sys.argv
    refine = "refine" in sys.argv
    for updated in [True] if refine else [False, True]:
        for row in frames(
            folder,
            logs
            / ("straight10" if straight else ("newclear9" if updated else "reach8")),
            updated,
            refine=refine,
            straight_target=straight,
        ):
            print(json.dumps(dict(updated=updated, **row)), flush=True)
