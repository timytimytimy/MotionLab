"""Find a two-foot start using the sole plane as an initial guess only."""

import mujoco as mj
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation


def foot_loads(m, d):
    floor = m.geom("floor").id
    values = np.zeros((2, 2))
    for i, c in enumerate(d.contact):
        if floor not in c.geom or c.efc_address < 0:
            continue
        g = c.geom2 if c.geom1 == floor else c.geom1
        name = m.body(m.geom_bodyid[g]).name
        if not name.startswith(("calcn_", "toes_")):
            raise ValueError("foreign support")
        side = name[-1]
        f = np.zeros(6)
        mj.mj_contactForce(m, d, i, f)
        z = (1 if c.geom1 == floor else -1) * (f[:3] @ c.frame.reshape(3, 3))[2]
        axis = d.body("calcn_" + side).xmat.reshape(3, 3)[:, 0]
        front = axis @ (c.pos - d.joint("ankle_angle_" + side).xanchor) >= 0
        values["lr".index(side), int(front)] += z
    return values


def admissible(residual, loads):
    if np.shape(residual) != (6,) or np.shape(loads) != (2, 2):
        raise ValueError("shape")
    return bool(
        np.isfinite(loads).all()
        and np.all(loads[:, 0] > 0)
        and np.all(loads[:, 1] >= 0)
        and np.isfinite(residual).all()
        and np.max(abs(residual)) <= 1e-6
    )


def balanced(m, d):
    if np.any(d.qvel) or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("static free base required")
    initial = d.qpos.copy()
    R = Rotation.from_quat(np.roll(initial[3:7], -1))
    scratch = mj.MjData(m)
    scratch.qpos[:] = initial
    floor = m.geom("floor").id

    def balance(x):
        rot = Rotation.from_rotvec([x[1], x[2], 0]) * R
        scratch.qpos[3:7] = np.roll(rot.as_quat(), 1)
        scratch.qpos[2] = initial[2] + x[0]
        scratch.qacc[:] = 0
        mj.mj_inverse(m, scratch)
        return scratch.qfrc_inverse[:6].copy()

    old = balance(np.zeros(3))
    groups = [[], [], [], []]
    for g in np.flatnonzero(m.geom_contype):
        n = m.body(m.geom_bodyid[g]).name
        if not n.startswith(("calcn_", "toes_")):
            continue
        s = n[-1]
        axis = scratch.body("calcn_" + s).xmat.reshape(3, 3)[:, 0]
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_CAPSULE:
            continue
        for sign in (-1, 1):
            offset = sign * m.geom_size[g, 1]
            point = scratch.geom_xpos[g] + offset * scratch.geom_xmat[g, [2, 5, 8]]
            fwd = axis @ (point - scratch.joint("ankle_angle_" + s).xanchor) >= 0
            groups[2 * "lr".index(s) + int(fwd)].append((g, offset))
    if not all(groups):
        raise ValueError("insufficient sole coverage")

    def plane(x):
        balance(x)
        return np.array(
            [
                min(
                    scratch.geom_xpos[g, 2]
                    + offset * scratch.geom_xmat[g, 8]
                    - m.geom_size[g, 0]
                    - scratch.geom_xpos[floor, 2]
                    for g, offset in ids
                )
                for ids in groups
            ]
        )

    seed = least_squares(plane, np.zeros(3)).x

    def tilt(x):
        def vertical(z):
            return balance([z, *x])[2]

        span = 0.001
        while span <= 0.128 and vertical(-span) * vertical(span) > 0:
            span *= 2
        if span > 0.128:
            raise ValueError("unbracketed")
        z = brentq(vertical, -span, span, xtol=1e-14)
        return balance([z, *x])[3:]

    candidates = []
    for start in [seed[1:], np.zeros(2)]:
        fit = least_squares(tilt, start, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        tilt(fit.x)
        res = scratch.qfrc_inverse[:6].copy()
        loads = foot_loads(m, scratch)
        candidates.append((float(np.max(abs(res))), loads.tolist()))
        if fit.success and admissible(res, loads):
            d.qpos[:7] = scratch.qpos[:7]
            contacts = [
                c for c in scratch.contact if floor in c.geom and c.efc_address >= 0
            ]
            return {
                "pre_force_N": np.linalg.norm(old[:3]),
                "pre_moment_Nm": np.linalg.norm(old[3:]),
                "dz_mm": 1000 * (d.qpos[2] - initial[2]),
                "roll_deg": np.degrees(fit.x[0]),
                "pitch_deg": np.degrees(fit.x[1]),
                "post_force_N": np.linalg.norm(res[:3]),
                "post_moment_Nm": np.linalg.norm(res[3:]),
                "inverse_contacts": len(contacts),
                "max_depth_mm": max(-1000 * c.dist for c in contacts),
                "left_rear_N": loads[0, 0],
                "right_rear_N": loads[1, 0],
            }
    raise ValueError(("not balanced", candidates))
