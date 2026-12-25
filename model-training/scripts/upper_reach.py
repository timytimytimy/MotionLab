"""Fit both isolated pregrasp frames to one transverse shaft at fixed SC/AC inputs."""

import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_jig import initial, jig
from scipy.optimize import least_squares
from upper_contact import AC, SC, Exact, build, save, sweep

JOINTS = [
    "elv_angle",
    "shoulder_elv",
    "shoulder_rot",
    "elbow_flex",
    "pro_sup",
    "deviation",
    "flexion",
]


@lru_cache
def local(s):
    d, R, p = initial(jig(s, 1), s)
    w = d.body("capitate_" + s)
    return (p + np.outer([-0.09, 0.09], R[:, 0]) - w.xpos) @ w.xmat.reshape(3, 3)


def endpoints(d, s):
    w = d.body("capitate_" + s)
    return w.xpos + local(s) @ w.xmat.reshape(3, 3).T


def fit(ex, d, pose, s, goal, fixed, *, warm=False):
    m = ex.m
    names = [n + "_" + s for n in JOINTS if not (fixed and n == "shoulder_elv")]
    idx = [ex.names.index(n) for n in names]
    bounds = np.array([ex.source_ranges[n] for n in names]).T

    def fun(x):
        B = ex.forward(d, pose | dict(zip(names, x, strict=True)))
        pos = endpoints(d, s)
        blocks = []
        for p in pos:
            jac = np.zeros((3, m.nv))
            mj.mj_jac(m, d, jac, None, p, m.body("capitate_" + s).id)
            blocks.append(jac @ B[:, idx])
        fun.jac = np.vstack(blocks)
        return (pos - goal).ravel()

    seed = np.deg2rad([0, 75, 0, 95, 65, 0, 0])
    if fixed:
        seed = np.delete(seed, 1)
    if warm:
        seed = np.array([pose[n] for n in names]).clip(*bounds)
    ans = least_squares(
        fun, seed, bounds=bounds, jac=lambda x: fun.jac, max_nfev=80, gtol=1e-11
    )
    return dict(zip(names, ans.x, strict=True))


def run(folder, fixed):
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    for deg in (0, 30, 60, 90):
        link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
        q = {k + "_" + s: src.joint(k + "_" + s).qpos[0] for s in "rl" for k in SC + AC}
        for n in ex.names:
            if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                q[n] = 0.6
            if n.startswith("cmc_flexion"):
                q[n] = 0.7
        B = ex.forward(d, q)
        R = d.body("torso").xmat.reshape(3, 3).copy()
        base = d.body("torso").xpos.copy()
        for a in list(sweep(ex, d, B, deg)):
            if (a["face"], a["level"]) not in {("back", 2), ("back", 4), ("chest", 7)}:
                continue
            pose = q | {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
            ex.forward(d, pose)
            start = {s: d.body("scapula_" + s).xmat.copy() for s in "rl"}
            goals = {}
            for s, sign in zip("rl", [1, -1], strict=True):
                goals[s] = (
                    base
                    + np.array(
                        [
                            [a["x_mm"] / 1000, a["height_mm"] / 1000, sign * (0.39 - z)]
                            for z in [-0.09, 0.09]
                        ]
                    )
                    @ R.T
                )
                pose.update(fit(ex, d, pose, s, goals[s], fixed))
            B1 = ex.forward(d, pose)
            actual = next(
                v
                for v in sweep(ex, d, B1, deg)
                if (v["face"], v["level"]) == (a["face"], a["level"])
            )
            for s in "rl":
                yield dict(
                    fixed=int(fixed),
                    chart_deg=deg,
                    rotation_deg=np.rad2deg(
                        np.arccos(
                            np.clip(
                                (start[s] @ d.body("scapula_" + s).xmat - 1) / 2, -1, 1
                            )
                        )
                    ),
                    face=a["face"],
                    level=a["level"],
                    side=s,
                    err_mm=1000
                    * np.linalg.norm(endpoints(d, s) - goals[s], axis=1).max(),
                    blade_mm=actual["right_mm" if s == "r" else "left_mm"],
                    **{j: np.rad2deg(pose[j + "_" + s]) for j in JOINTS},
                )


if __name__ == "__main__":
    save(
        Path(sys.argv[2]),
        "reach",
        [row for fixed in (True, False) for row in run(Path(sys.argv[1]), fixed)],
    )
