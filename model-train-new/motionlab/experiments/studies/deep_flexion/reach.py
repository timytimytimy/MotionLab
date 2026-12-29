"""Constrained bottom feasibility on scratch kinematics. Never a live command."""

import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from motionlab.body.subjects import standing
from motionlab.body.physics import retarget
from motionlab.data.reference import Posture
from motionlab.data.artifacts import write_csv
from .anatomy import assemble, source


def shortening(body):
    m = body.m
    d = body.d
    z = []
    for side in "rl":
        name = "thigh_calf_" + side
        stop = m.tendon_lengthspring[m.tendon(name).id, 0]

        def site(key):
            i = m.site(key).id
            b = m.site_bodyid[i]
            return d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.site_pos[i]

        gap = site("tissue_femur_" + side) - site("tissue_tibia_" + side)
        z.append(1000 * (stop - np.linalg.norm(gap)))
    return np.asarray(z)


def bottom(
    body,
    seed,
    goal,
    compression=4.0,
    reserve=2.0,
    drift=15.0,
    neutral=0.0,
    balance=0.3,
    minimum_head=0.0,
):
    """Ask for short tissue separation, balanced CoM and grounded feet."""
    m = body.m
    lo, hi = m.jnt_range[body.ids].T
    lower = np.r_[np.full(6, -2.0), lo + np.deg2rad(reserve)]
    upper = np.r_[np.full(6, 2.0), hi - np.deg2rad(reserve)]
    coeff = np.r_[np.full(6, 1.0), [9.0, 6.0, 6.0], np.full(14, 1.5), np.full(14, 2.0)]

    def objective(y):
        body.set(y)
        delta, feet, hip = body.measure()
        return np.r_[
            feet.ravel() * 2,
            (body.d.xmat[body.feet] - body.orientation).ravel() * 180,
            (delta[:2] - np.array([drift, 0.0])) * balance,
            delta[2] - goal,
            np.minimum(shortening(body) - compression, 0.0) * 2,
            np.maximum(hip + 50, 0) * 0.25,
            (y - seed) * coeff,
            (y[6:9] - body.start[6:9]) * neutral,
            max(0.0, minimum_head - body.d.body("head").xpos[2]) * 1200,
        ]

    result = least_squares(
        objective,
        seed.clip(lower, upper),
        bounds=(lower, upper),
        ftol=1.0e-7,
        gtol=2.0e-6,
        max_nfev=110,
    )
    body.set(result.x)
    return result.x


def angles(body):
    return {
        name + side: np.degrees(body.d.joint(name + "_" + side).qpos[0])
        for name in (
            "knee_angle",
            "hip_flexion",
            "hip_adduction",
            "hip_rotation",
            "ankle_angle",
        )
        for side in "rl"
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("web", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--widths", nargs="+", type=int, default=[350, 310, 390, 430, 470, 510]
    )
    p.add_argument(
        "--goals", nargs="+", type=float, default=[460.0, 480.0, 500.0, 520.0]
    )
    a = p.parse_args()
    m = assemble(source(a.archive))
    rows = []
    for width in a.widths:
        reset = standing(m, a.web, width)
        body = Posture(m, reset["stand"])
        raw = retarget(m, a.web, 320, width=width / 1000.0)["qpos"]
        seed = body.flat(raw[len(raw) // 2])
        for goal in a.goals:
            bottom(body, seed, goal)
            delta, feet, hip = body.measure()
            row = dict(
                width=width,
                goal=goal,
                depth=delta[2],
                drift=abs(delta[:2]).max(),
                max_foot=np.linalg.norm(feet, axis=1).max(),
                min_compression=shortening(body).min(),
                worst_hip=hip.max(),
                lumbar_deg=np.degrees(body.d.joint("flex_extension").qpos[0]),
                **angles(body),
            )
            print(*[round(float(x), 2) for x in row.values()], flush=True)
            rows.append(row)
            write_csv(a.out, rows)


if __name__ == "__main__":
    main()
