"""Minimum displacement initial clearance. No force or policy objective."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from bone_rod import Rod
from handle_meter import trial
from native_report import save
from scipy.optimize import minimize


def place(m, d):
    rod = Rod(m)
    pads = np.flatnonzero(m.geom_contype)
    seed = d.qpos.copy()
    center = d.mocap_pos[0].copy()
    old = d.geom_xpos[pads].copy()
    # Hold wrist and forearm still. Distances in mm, angles in radians.
    ids = [
        i for i in range(m.njnt) if m.joint(i).name not in ("flexion_r", "deviation_r")
    ]
    if m.nq != m.njnt or np.any(~m.jnt_limited[ids].astype(bool)):
        raise ValueError("joint map")

    def update(x):
        d.qpos[ids] = x[:-2]
        d.mocap_pos[0, 1:] = center[1:] + 0.001 * x[-2:]
        mj.mj_fwdPosition(m, d)

    def objective(x):
        update(x)
        delta = 1000 * (d.geom_xpos[pads] - old)
        return (delta**2).sum() + x[-2:] @ x[-2:]

    def clearance(x):
        update(x)
        return (
            np.array(
                [
                    1000
                    * (
                        mj.mj_geomDistance(m, d, i, rod.rod, 0.1, None)
                        - m.geom_margin[i]
                        - m.geom_margin[rod.rod]
                    )
                    for i in pads
                ]
            )
            - 0.001
        )

    x = np.r_[seed[ids], [0.0, 0.0]]
    if np.min(clearance(x)) < 0:
        res = minimize(
            objective,
            x,
            bounds=[*m.jnt_range[ids], (None, None), (None, None)],
            constraints={"type": "ineq", "fun": clearance},
            method="SLSQP",
            options={"maxiter": 200, "ftol": 1e-9},
        )
        if not res.success:
            raise ValueError(res.message)
        x = res.x
    gap = clearance(x)
    mj.mj_forward(m, d)
    lower = 1000 * min(v for _, _, v in rod.distances(d))
    if lower <= 0 or np.min(gap) < -1e-5 or any(c.efc_address >= 0 for c in d.contact):
        raise ValueError(("invalid geometry", lower, min(gap), d.ncon))
    return {
        "shaft_shift_mm": np.linalg.norm(x[-2:]),
        "max_angle_change_deg": np.rad2deg(max(abs(d.qpos - seed))),
        "min_margin_clearance_mm": min(gap) + 0.001,
        "start_plane_mm": lower,
    }


def check(mm, ms):
    state = {}

    def reset(m, d):
        state.update(place(m, d))

    return trial(mm, ms, reset=reset) | state


if __name__ == "__main__":
    mm = int(sys.argv[2])
    save(Path(sys.argv[1]), f"reset_{mm}", [check(mm, ms) for ms in (1, 0.5, 0.25)])
