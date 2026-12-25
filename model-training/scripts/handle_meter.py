"""Fixed cylindrical bench: keep opposite half loads, net push and summed normals separate."""

import hashlib
import subprocess
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from bone_rod import Rod
from floor_grip import initial, model
from grip_audit import duplicates
from grip_jig import hand_spec
from native_report import save

SHA = "54f306bab8f7c81872065e33b73928661808d026bd40f748b44c95af7d238834"


def published(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("edition")
    raw = subprocess.check_output(
        ["pdftotext", "-raw", str(path.resolve()), "-"], text=True
    )
    table = raw.split(
        "Grip (N) Push (N) PP(kPa) SD Zone PP(kPa) SD Zone PP(kPa) SD Zone"
    )[1]
    result = []
    grip = None
    for line in table.strip().splitlines()[:19]:
        fields = line.split()
        if len(fields) == 11:
            grip = int(fields.pop(0))
        if len(fields) != 10 or grip is None:
            raise ValueError("layout")
        push = int(fields.pop(0))
        for k, size in enumerate((48, 40, 30)):
            mean, sd, zone = fields[3 * k : 3 * k + 3]
            result.append((size, grip, push, float(mean), float(sd), int(zone)))
    expected = {
        (d, g, p)
        for d in (30, 40, 48)
        for g in (0, 15, 30, 50, 75)
        for p in (0, 25, 50, 75)
        if g + p
    }
    if {r[:3] for r in result} != expected:
        raise ValueError("inventory")
    for size in (30, 40, 48):
        for push in (False, True):
            group = [r for r in result if r[0] == size and bool(r[2]) == push]
            yield {
                "diameter_mm": size,
                "push_present": int(push),
                "cells": len(group),
                "zone1": sum(r[5] == 1 for r in group),
                "zone3": sum(r[5] == 3 for r in group),
                "zone4": sum(r[5] == 4 for r in group),
                "mean_within_cell_cv": np.mean([r[4] / r[3] for r in group]),
            }


def halves(x, force, n):
    if (
        x.shape != force.shape
        or x.ndim != 2
        or x.shape[1] != 3
        or n.shape != (3,)
        or not np.isfinite(np.r_[x.ravel(), force.ravel(), n]).all()
    ):
        raise ValueError("geometry")
    np.testing.assert_allclose(n @ n, 1.0, atol=1e-10, rtol=0)
    side = x @ n
    if np.any(abs(side) < 1e-10):
        raise ValueError("split boundary")
    push = force @ n
    return -push[side > 0].sum(), push[side < 0].sum(), push.sum()


def mounted(mm):
    ref = model("r", 5, wrist=True)
    start = initial(ref, "r", 0.15)
    s = hand_spec("r", True, wrist=True)
    b = s.worldbody.add_body(name="handle", mocap=True)
    b.add_geom(
        name="rod",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[mm / 2000, 0.13, 0],
        contype=0,
        conaffinity=5,
    )
    m = s.compile()
    m.geom_contype[duplicates(m)] = 0
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    d = mj.MjData(m)
    for i in range(m.njnt):
        name = m.joint(i).name
        d.joint(name).qpos[:] = start.joint(name).qpos
    for i in range(m.nu):
        d.ctrl[i] = start.ctrl[ref.actuator(m.actuator(i).name).id]
    mj.mj_forward(m, d)
    d.mocap_pos[0] = (
        start.geom("rod").xpos - start.body("lunate_r").xpos + d.body("lunate_r").xpos
    )
    d.mocap_quat[0] = start.qpos[-4:]
    mj.mj_forward(m, d)
    return m, d


def meter(m, d, rod):
    pos = []
    force = []
    total = 0.0
    depth = 0.0
    for i, c in enumerate(d.contact):
        if rod not in c.geom or c.efc_address < 0:
            continue
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        if f[0] <= 0:
            continue
        offset = c.pos - d.geom_xpos[rod]
        if abs(offset[0]) >= m.geom_size[rod, 1]:
            raise ValueError("cap")
        pos.append(offset)
        force.append((1 if c.geom2 == rod else -1) * (f[:3] @ c.frame.reshape(3, 3)))
        total += f[0]
        depth = max(depth, -1000 * c.dist)
    x = np.array(pos).reshape(-1, 3)
    y = np.array(force).reshape(-1, 3)
    a, b, p = halves(x, y, np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(b - a, p, atol=1e-10, rtol=0)
    return a, b, p, total, depth, len(pos), np.linalg.norm(y.sum(0))


def trial(mm, ms, *, reset=None):
    m, d = mounted(mm)
    if reset is not None:
        reset(m, d)
    m.opt.timestep = ms * 0.001
    rod = Rod(m)
    start = max([0.0] + [-1000 * c.dist for c in d.contact if rod.rod in c.geom])
    planes = []
    vertices = []
    samples = []
    for i in range(round(300 / ms)):
        mj.mj_step(m, d)
        if d.warning.number.any():
            raise RuntimeError(d.time)
        samples.append(meter(m, d, rod.rod))
        _, v, h = zip(*rod.distances(d), strict=True)
        planes.append(1000 * min(h))
        vertices.append(1000 * min(v))
    a = np.array(samples)
    last = a[-round(50 / ms) :]
    return {
        "diameter_mm": mm,
        "ms": ms,
        "start_overlap_mm": start,
        "min_vertex_mm": min(vertices),
        "lower_mm": min(planes),
        "peak_overlap_mm": a[:, 4].max(),
        "max_hits": int(max(a[:, 5])),
        "plus_inward_N": last[:, 0].mean(),
        "minus_inward_N": last[:, 1].mean(),
        "net_z_N": last[:, 2].mean(),
        "sum_normal_N": last[:, 3].mean(),
        "net_norm_N": last[:, 6].mean(),
        "net_z_sd_N": last[:, 2].std(),
    }


if __name__ == "__main__":
    path, out = sys.argv[1:]
    save(Path(out), "reference", list(published(Path(path))))
    save(
        Path(out),
        "handle",
        [trial(mm, ms) for mm in (29, 30, 40, 48) for ms in (1, 0.5, 0.25)],
    )
