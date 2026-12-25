"""Minimum missing upward support at bar center, with no upper limb moment.
Counterfactual only. Never creates a force in the simulator.
"""

from pathlib import Path
import sys
import numpy as np
from bar_balance import run, save
from bar_capacity import bracket


def inspect(deg, level, A, lo, hi, t, C, W, g, normals):
    # The bypass supports a fraction of weight at the bar center, without a couple.
    # This leaves exactly the reduced load in the original problem.
    for mu in (0.5, 1.0):
        inner, outer = [
            bracket(A, lo, hi, t, C, W, g, normals, mu, 256, i) for i in (True, False)
        ]
        yield dict(
            deg=deg,
            level=level,
            mu=mu,
            empty=int(outer is None),
            min_required_N=max(0, 20 - outer[1]) * np.linalg.norm(g)
            if outer and outer[0] <= 20
            else None,
            feasible_N=max(0, 20 - inner[1]) * np.linalg.norm(g)
            if inner and inner[0] <= 20
            else None,
        )


if __name__ == "__main__":
    folder, lib, source, out = sys.argv[1:]
    save(
        Path(out), "bypass", list(run(Path(folder), lib, Path(source), inspect=inspect))
    )
