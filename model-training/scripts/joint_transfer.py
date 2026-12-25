"""Prescribed source-coordinate probes. Deliberately do not integrate extra hinges."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from exact_joints import Exact
from joint_source import error, host, model
from mechanics import arms, project
from path_inventory import topology
from reach_replay import frames


def endpoints(m):
    items = []
    for i in range(m.nu):
        pts, ws = topology(m, i)
        for j, g, _, shape, _, r in ws:
            for k in (j, j + 1):
                items.append(
                    (i, m.site(pts[k][0]).id, m.geom(g).id, shape == "sphere", r)
                )
    if len(items) != 524:
        raise ValueError(len(items))
    ids, site, geom, sphere, radius = map(np.asarray, zip(*items))
    gaps = np.full(len(items), np.inf)

    def observe(d):
        uvw = np.einsum(
            "ij,ijk->ik",
            d.site_xpos[site] - d.geom_xpos[geom],
            d.geom_xmat[geom].reshape(-1, 3, 3),
        )
        uvw[~sphere, 2] = 0
        np.minimum(gaps, np.linalg.norm(uvw, axis=1) - radius, out=gaps)

    def report():
        return {
            m.actuator(i).name: float(1000 * min(gaps[ids == i]))
            for i in np.unique(ids)
            if min(gaps[ids == i]) < 0
        }

    return observe, report


def checks(folder, log):
    ex = Exact(folder)
    m = ex.m
    d = mj.MjData(m)
    for name, (master, f) in ex.curves.items():
        if not master.startswith("knee"):
            continue
        lo, hi = m.joint(name).range
        grid = np.linspace(0, 2.09439, 12001)
        values = np.array([f.calcValue(os.Vector(1, v)) for v in grid])
        x = np.maximum(0, np.maximum(lo - values, values - hi))
        yield dict(
            test="limits",
            name=name,
            max_violation=x.max(),
            count=int((x > 0).sum()),
            peak_deg=np.degrees(grid[x.argmax()]),
        )
    loads = np.random.default_rng(108).uniform(0, 100, m.nu)
    for t in np.linspace(0.05, 0.95, 5):
        q = {
            n + s: v
            for n, v in [
                ("flexion_", 1.45 * t - 0.7),
                ("deviation_", 0.56 * t - 0.16),
                ("knee_angle_", 2 * t),
            ]
            for s in "rl"
        }
        B = ex.forward(d, q)
        A = arms(m, d, B)
        if A.shape != (416, 74):
            raise ValueError(A.shape)
        for n in q:
            h = 1e-6

            def length(z):
                ex.forward(d, {**q, n: q[n] + z})
                return d.actuator_length.copy()

            err = (length(-h) - length(h)) / (2 * h) - A[:, ex.names.index(n)]
            yield dict(
                test="muscles",
                name=n,
                q=q[n],
                mm=1000 * max(abs(err)),
                Nm=abs(loads @ err),
                worst=m.actuator(int(np.argmax(abs(err)))).name,
            )
    base = model(folder)
    state = mj.MjData(base)
    for x in np.linspace(-0.174, 0.436, 62):
        ex.forward(d, {"deviation_r": x})
        for sign in (1, -1):
            if (
                not base.joint("deviation_r").range[0]
                <= sign * x
                <= base.joint("deviation_r").range[1]
            ):
                continue
            state.joint("deviation_r").qpos[0] = sign * x
            project(base, state)
            yield dict(
                test="sign",
                sign=sign,
                x=x,
                err=error(host(state, "capitate_r"), host(d, "capitate_r")),
            )
    old = old_result = None
    new, new_result = endpoints(m)
    rows = []

    def record(base, state, h, gap):
        nonlocal old, old_result
        if old is None:
            old, old_result = endpoints(base)
        d.qpos[:7] = state.qpos[:7]
        q = {n: state.joint(n).qpos[0] for n in ex.names}
        ex.forward(d, q)
        old(state)
        new(d)
        for s, sign in [("r", -1), ("l", 1)]:
            goal = np.array([base.geom("shaft").pos[0], 0.27 * sign, h])
            b = "capitate_" + s
            offset = np.array([0, -0.075, 0.035 * sign]) - m.body(b).pos

            def miss(data):
                return 1000 * np.linalg.norm(
                    data.body(b).xpos + data.body(b).xmat.reshape(3, 3) @ offset - goal
                )

            rows.append(
                dict(
                    test="grip",
                    side=s,
                    h=h,
                    old_mm=miss(state),
                    new_mm=miss(d),
                    elbow=q["elbow_flex_" + s],
                    wrist=q["flexion_" + s],
                    shoulder=q["shoulder_rot_" + s],
                )
            )

    list(frames(folder, log, True, 201, record, straight_target=True))
    yield from rows
    yield dict(test="inside", old=old_result(), new=new_result())


if __name__ == "__main__":
    for r in checks(*map(Path, sys.argv[1:3])):
        print(json.dumps(r, allow_nan=False), flush=True)
