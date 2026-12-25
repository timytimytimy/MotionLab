"""Instantaneous static load bounds from measured contacts and muscle moment arms."""

import json

import mujoco as mj
import numpy as np
from grip_audit import jig, run
from scipy.optimize import linprog
from standing_cpu import torque_map


def bound(m, state):
    d = mj.MjData(m)
    d.qpos[:] = state.qpos
    mj.mj_forward(m, d)
    rod = m.geom("rod").id
    load = m.body("load").id
    columns = []
    depth = 0
    for c in d.contact:
        if rod not in c.geom:
            continue
        other = c.geom[0] if c.geom[1] == rod else c.geom[1]
        if m.geom_contype[other] != 1:
            continue
        depth = max(depth, -c.dist)
        J, K = np.empty((2, 3, m.nv))
        mj.mj_jac(m, d, J, None, c.pos, load)
        mj.mj_jac(m, d, K, None, c.pos, m.geom_bodyid[other])
        frame = c.frame.reshape(3, 3) * (1 if c.geom[1] == rod else -1)
        for i in (1, 2):
            for sign in (-1, 1):
                columns.append(
                    (frame[0] + sign * c.friction[i - 1] * frame[i]) @ (J - K)
                )
    if not columns:
        return {"contacts": 0, "max_N": 0}
    passive, gain = torque_map(m, d)
    active = gain[:, np.any(abs(gain) > 1e-10, axis=0)]
    # Remove rod weight and solve for a new downward force at its COM.
    weight = np.zeros(m.nv)
    weight[-6:-3] = m.opt.gravity / np.linalg.norm(m.opt.gravity)
    target = d.qfrc_bias - d.qfrc_passive - passive
    target[-6:] = 0
    rays = np.array(columns).T[-6:]
    contact = linprog(
        np.ones(len(columns)), A_eq=rays, b_eq=-49.05 * weight[-6:], bounds=(0, None)
    )
    if contact.status not in (0, 2):
        raise RuntimeError(contact.message)
    A = np.column_stack([*columns, active, weight])
    obj = np.zeros(A.shape[1])
    obj[-1] = -1
    res = linprog(
        obj,
        A_eq=A,
        b_eq=target,
        bounds=[(0, None)] * len(columns) + [(0, 1)] * active.shape[1] + [(0, None)],
    )
    if res.status not in (0, 2, 3):
        raise RuntimeError(res.message)
    return dict(
        rod_only_49N=contact.success,
        contacts=len(columns) // 4,
        peak_mm=depth * 1000,
        status=res.status,
        max_N=-res.fun if res.success else None,
    )


def compare():
    m = jig("r", 5, rack=True)
    rows = []
    for rack in (False, True):

        def sample(m, d, R, p, t, *args):
            if t in [0, 40, 100, 200, 300, 400, 600, 1000, 1480]:
                rows.append(dict(rack=rack, t_ms=t + 2, **bound(m, d)))

        run(m, "r", 2, rack, duration=1500, record=sample)
    return rows


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
