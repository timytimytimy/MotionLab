"""Opt-in geometry experiment, using the same fixed load jig as CPU 31."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change
from floor_grip import initial, model, run
from intrinsic_map import donor
from native_report import save


def pivot(ref):
    d = mj.MjData(ref)
    mj.mj_forward(ref, d)
    b = d.body("firstmc")
    p = (d.joint("cmc_flexion").xanchor - b.xpos) @ b.xmat.reshape(3, 3)
    a = d.joint("cmc_flexion").xaxis
    v = d.joint("cmc_abduction").xaxis
    n = np.cross(a, v)
    return p, abs(p @ (n / np.linalg.norm(n)))


def install(m, side, p):
    j = m.joint("cmc_flexion_" + side)
    if m.body(j.bodyid[0]).name != "firstmc_" + side or np.any(j.pos):
        raise ValueError(side)
    j.pos[:] = p * np.array([1, 1, 1 if side == "r" else -1])
    mj.mj_setConst(m, mj.MjData(m))


def replay(folder, side, dest):
    p, gap = pivot(donor(folder)[0])
    print(p, gap, flush=True)
    rows = []
    for adjusted in (False, True):
        m = model(side, 5, wrist=True)
        d = initial(m, side, 0.15)
        pos = d.body("distal_thumb_" + side).xpos.copy()
        install(m, side, p)
        d = initial(m, side, 0.15)
        delta = np.linalg.norm(d.body("distal_thumb_" + side).xpos - pos) * 1000
        overlap = max(
            [0] + [-1000 * c.dist for c in d.contact if m.geom("rod").id in c.geom]
        )
        if adjusted:
            change(m, True, False)
        for ms in (1, 0.5, 0.25):
            r = run(m, side, ms, hard=False, ellipse=True)
            r.pop("trace")
            rows.append(
                dict(
                    mode="shape_no_rotor" if adjusted else "host",
                    shift_mm=delta,
                    initial_mm=overlap,
                    **r,
                )
            )
            save(dest, "pivot_" + side, rows)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
