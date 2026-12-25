"""Shared foot targets; this samples a kinematic branch, not a loaded pull."""

import json
import sys
from pathlib import Path

import numpy as np
from stance_reach import bounds, reference, solve
from trunk_frames import variant


def grid(folder):
    ref = reference(folder / "lumbar.osim")
    m = variant(folder, shaft=True)
    prev = None
    for r in solve(
        m,
        stance=True,
        avoid=True,
        domain=bounds(m, ref),
        shared=True,
        heights=np.linspace(0.225, 0.325, 11),
    ):
        x = np.array(r["pose"])
        r["max_angle_step_rad"] = (
            None if prev is None else max(abs(x[2:-3] - prev[2:-3]))
        )
        prev = x
        yield r


if __name__ == "__main__":
    for r in grid(Path(sys.argv[1])):
        print(json.dumps(r), flush=True)
