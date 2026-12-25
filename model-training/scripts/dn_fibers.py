"""Prescribed motion only. No force feedback to MuJoCo, no coupled dynamics claim."""

import json
import sys
from pathlib import Path

import numpy as np
from body_variant import build
from dn_case import Case
from lumbar_chart import restore_chart
from mechanics import TRUNK, project, setup
from moving_routes import Routes, install, verify
from side_check import correct
from trunk_frames import variant


def pose(m, c, p):
    d, _ = setup(m, p)
    for k, j in enumerate(TRUNK):
        d.joint(j).qpos[0] = (
            [0, -0.04, 0.02, 0, 0][p]
            if k == 0
            else 0.01
            if (k, p) in [(1, 3), (2, 4)]
            else 0
        )
    project(m, d)
    return c.pose(m, d)


def trajectory(c, m, ms):
    q = pose(m, c, 0)
    # Isoactivation test at a prescribed knee and shoulder sweep, both sides.
    L, _ = c.eval(q)
    dt = ms * 0.001
    fibers = c.t["lopt"].copy()
    for _ in range(round(1 / dt)):
        fibers, _, _ = c.step(L, fibers, 0.3, dt)
    traces = []
    residual = np.zeros(416)
    for i in range(round(1 / dt) + 1):
        a = 0.5 - 0.5 * np.cos(2 * np.pi * i * dt)
        q[[68, 76]] = np.deg2rad(5 + 100 * a)
        q[[10, 37]] = np.deg2rad(10 + 100 * a) / c.scale["shoulder_elv_r"]
        L, R = c.eval(q)
        fibers, force, r = c.step(L, fibers, 0.3, dt)
        residual = np.maximum(residual, np.abs(r))
        traces.append(force)
    return np.array(traces), residual


def report(folder, c):
    m = variant(folder)
    correct(m)
    restore_chart(m, folder)
    errors = np.max([c.check(pose(m, c, p)) for p in range(5)], axis=0)
    a, u = trajectory(c, m, 1)
    b, v = trajectory(c, m, 2)
    delta = abs(a[::2] - b) / c.t["fmax"]
    elbow = []
    q = pose(m, c, 0)
    i = c.names.index("ANC")
    for deg in (0, 10, 50, 90, 120):
        q[13] = np.deg2rad(deg)
        L, _ = c.eval(q)
        state = c.t["lopt"]
        for _ in range(250):
            state, F, _ = c.step(L, state, 0.3, 0.002)
        elbow.append(dict(deg=deg, L_mm=1000 * L[i], force_N=F[i]))
    m2 = build(True)
    r = Routes(m2, folder / "mob7.osim")
    with install(m2, r):
        free = [verify(m2, r, p) for p in range(5)]
    return dict(
        free=free,
        elbow=elbow,
        channels=[
            dict(
                name=n,
                moving=int(sum(c.t["site_moving"][slice(*c.t["site_off"][i : i + 2])])),
                rigid=int(c.t["rigid"][i]),
                fd_m=errors[i],
                min_N=min(a[:, i]),
                max_N=max(a[:, i]),
                peak_delta_Fmax=max(delta[:, i]),
                residual=max(u[i], v[i]),
            )
            for i, n in enumerate(c.names)
        ],
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(json.dumps(report(folder, Case(folder, sys.argv[2])), allow_nan=False))
