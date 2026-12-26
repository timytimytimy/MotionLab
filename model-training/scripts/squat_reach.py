"""Offline kinematic witnesses only. Never pass poses to the dynamics or policy."""

import argparse

import mujoco as mj
import numpy as np
import opensim as osim
from rib_backward import DiscreteTrial
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from trc_ranges import violations


def inspect(env, data):
    m = env.m
    d = mj.MjData(m)
    q0 = env.fk.qpos.copy()
    legs = [
        m.joint(name + "_" + s)
        for s in "rl"
        for name in (
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "knee_angle",
            "ankle_angle",
            "subtalar_angle",
        )
    ]
    pos = [j.qposadr[0] for j in legs]
    feet = [m.body("calcn_" + s).id for s in "rl"]
    curves = env.session.live.knee.curves

    def fk(q):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return d.subtree_com[1].copy(), d.xpos[feet], d.xmat[feet]

    com, anchor, rot = fk(q0)
    ref = data["qpos"]
    assert ref.shape[1] == m.nq
    z = np.array([fk(q)[0][2] for q in ref])
    print(
        "reference frames, violations, drop mm",
        len(z),
        sum(bool(list(violations(m, q))) for q in ref),
        1000 * (z[0] - z.min()),
    )
    for j in legs:
        a = ref[:, j.qposadr[0]]
        print(
            j.name,
            "peak deg, frames within 0.1 deg of upper bound",
            np.degrees(a.max()),
            sum(a > j.range[1] - np.radians(0.1)),
        )

    def pose(x):
        q = q0.copy()
        q[:3] += x[:3]
        q[3:7] = np.roll(
            (
                Rotation.from_rotvec(x[3:6]) * Rotation.from_quat(np.roll(q0[3:7], -1))
            ).as_quat(),
            1,
        )
        q[pos] = x[6:]
        for i, _, k, _, fn in curves:
            q[i] = fn.calcValue(osim.Vector(1, float(q[k])))
        return q

    x = np.r_[np.zeros(6), q0[pos]]
    low, high = np.array([j.range for j in legs]).T
    low += np.radians(0.5)
    high -= np.radians(0.5)
    bounds = (np.r_[np.full(6, -np.inf), low], np.r_[np.full(6, np.inf), high])

    # Initialize the flexed-hip IK branch, independent of the policy.
    x[4] = 0.07
    x[[6, 12]] = 0.35
    x[[9, 15]] = 0.35
    x[[10, 16]] = 0.17
    for mm in [*range(5, 321, 5), 321]:
        seed = x.copy()

        def residual(y, target=mm, previous=seed):
            c, p, r = fk(pose(y))
            return np.r_[
                c - com + [0, 0, target / 1000],
                (p - anchor).ravel(),
                (r - rot).ravel(),
                0.0001 * (y - previous),
            ]

        result = least_squares(residual, x, bounds=bounds, gtol=1e-11, max_nfev=150)

        x = result.x
        q = pose(x)
        c, feet_pos, feet_rot = fk(q)
        errors = [
            np.linalg.norm(c - com + [0, 0, mm / 1000]),
            np.linalg.norm(feet_pos - anchor, axis=1).max(),
            np.abs(feet_rot - rot).max(),
        ]
        bad = list(violations(m, q))
        if bad or not np.isfinite(errors).all() or max(errors) > 1e-5:
            raise ValueError((mm, errors, bad))
        if mm in (65, 70, 80, 120, 321):
            print(
                mm,
                "COM error m, foot error m, rotation error",
                errors,
                "hip knee ankle deg",
                np.degrees(q[pos])[[0, 3, 4, 6, 9, 10]],
                "head z",
                d.body("head").xpos[2],
                "COM z",
                c[2],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis")
    args = p.parse_args()
    env = DiscreteTrial(task="dip", posture="girdle", horizon=150, ms=0.5)
    try:
        env.reset(seed=7)
        with np.load(args.analysis) as data:
            inspect(env, data)
    finally:
        env.close()
