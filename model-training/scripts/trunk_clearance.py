"""Bone surface intersections for candidate paths, SI. Meshes are visual, not anatomical labels."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_audit import limits
from joint_source import model
from mechanics import TRUNK, project
from native_report import save
from path_inventory import topology

NAMES = [n + "_" + s for n in ("rect_abd", "IL_L2", "IL_L3", "IL_L4") for s in "rl"]
BONES = {"torso", "sacrum", "pelvis", *[f"lumbar{k}" for k in range(1, 6)]}


def meshes(m):
    return [
        i
        for i in range(m.ngeom)
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
        and m.body(m.geom_bodyid[i]).name in BONES
    ]


def hits(m, d, indices, a, b):
    v = b - a
    length = np.linalg.norm(v)
    u = v / length
    for g in indices:
        dist = mj.mj_rayMesh(m, d, g, a, u)
        if 0 <= dist <= length:
            end = mj.mj_rayMesh(m, d, g, b, -u)
            if not 0 <= end <= length:
                raise ValueError("one-sided intersection")
            yield g, dist, end, length - dist - end


def summary(folder, N=512):
    m = model(folder)
    d = mj.MjData(m)
    geoms = meshes(m)
    bounds, _ = limits(m, folder)
    jj = [m.joint(n).id for n in TRUNK]
    lo, hi = np.array([bounds[j][0] for j in jj]).T
    sites = [[m.site(x[0]).id for x in topology(m, m.actuator(n).id)[0]] for n in NAMES]
    for k, q in enumerate(
        np.vstack([np.zeros(6), np.random.default_rng(1287).uniform(lo, hi, (N, 6))])
    ):
        d.qpos[m.jnt_qposadr[jj]] = q
        project(m, d)
        for n, (a, b) in zip(NAMES, d.site_xpos[sites]):
            for g, t, z, w in hits(m, d, geoms, a, b):
                yield dict(
                    sample=k,
                    name=n,
                    mesh=m.mesh(m.geom_dataid[g]).name,
                    from_a_mm=1000 * t,
                    from_b_mm=1000 * z,
                    span_mm=w * 1000,
                )


if __name__ == "__main__":
    dst = Path(sys.argv[2])
    dst.mkdir(exist_ok=True, parents=True)
    save(dst, "hits", list(summary(Path(sys.argv[1]))))
