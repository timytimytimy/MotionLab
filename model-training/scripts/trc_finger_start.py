"""Paired geometric control. Change only MCP5 abduction then recover shaft tangency."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from native_report import save
from scipy.optimize import brentq
from trc_fixture import build, surface
from trc_grasp import hand, radial
from trc_loaded_session import FRAMES, shaft
from trc_touch import finger


def geometry(r, s):
    m, d = r.m, r.d
    bar = d.geom("bar_load")
    skip = set(duplicates(m))
    others, little = [], []
    for g in np.flatnonzero(m.geom_contype):
        if g in skip or hand(m, g) != s:
            continue
        body = m.body(m.geom_bodyid[g]).name
        (little if finger(body) == 5 else others).append(g)

    def gap():
        mj.mj_fwdPosition(m, d)
        return min(radial(m, d, i, bar.xpos, bar.xmat.reshape(3, 3)) for i in little)

    def between():
        return min(
            1000 * mj.mj_geomDistance(m, d, a, b, 0.2, None)
            for a in little
            for b in others
        )

    return gap, between


def center(r, side):
    m, d = r.m, r.d
    j = m.joint("mcp5_abduction_" + side)
    idx = j.qposadr[0]
    joints = [m.joint(n + "_flexion_" + side) for n in ("mcp5", "pm5", "md5")]
    ids = np.array([x.qposadr[0] for x in joints])
    start = d.qpos[ids].copy()
    before = d.qpos[idx]
    gap, between = geometry(r, side)
    g0 = gap()
    prev = between()
    if abs(g0) > 1e-6:
        raise ValueError("start")
    d.qpos[idx] = j.range.mean()
    g1 = gap()
    goal = np.array([x.range[int(g1 > 0)] for x in joints])

    def edge(a):
        d.qpos[ids] = start + a * (goal - start)
        return gap()

    last = 0.0
    for u in np.arange(1, 33) / 32:
        if g1 * edge(u) <= 0:
            t = brentq(edge, last, u, xtol=1e-12)
            break
        last = u
    else:
        raise ValueError("no tangent")
    err = edge(t)
    if abs(err) > 1e-6:
        raise ValueError("gap")
    return {
        "side": side,
        "before_deg": np.degrees(before),
        "after_deg": np.degrees(d.qpos[idx]),
        "original_gap_mm": g0,
        "neutral_gap_mm": g1,
        "final_gap_mm": err,
        "flex_change_deg": np.degrees(abs(d.qpos[ids] - start)).max(),
        "other_before_mm": prev,
        "other_after_mm": between(),
    }


def pose(r, data, f):
    r.read(f)
    with np.load(data / f"dev01_{1 + FRAMES.index(f)}.npz", allow_pickle=False) as z:
        r.equipment.target_pose = shaft(z, f, r.equipment.mass)
        q = r.forward(z["qpos"][0])
    metrics = [dict(frame=f, **center(r, s)) for s in "lr"]
    q1 = r.d.qpos.copy()
    ids = set(np.flatnonzero(q != q1))
    allowed = {r.idx[n] for n in r.idx if n.startswith(("mcp5_", "pm5_", "md5_"))}
    if not ids.issubset(allowed):
        raise ValueError("non-digit change")
    r.forward(q1[:-7])
    return q1, metrics


if __name__ == "__main__":
    folder, lib, source, directory, dest = map(Path, sys.argv[1:6])
    rig = build(folder, lib, source, 20)
    surface(rig)
    rows = []
    for f in FRAMES:
        _, metrics = pose(rig, directory / "private_20", f)
        print(metrics, flush=True)
        rows.extend(metrics)
        save(dest, "center", rows)
