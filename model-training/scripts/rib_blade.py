"""Nonconvex scapula to rib mesh audit. No added contacts or forces."""

import sys
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
from upper_contact import AC, SC, Exact, build, save


def mesh(m, d, name):
    g = m.geom(name)
    i = g.id
    k = g.dataid[0]
    a = m.mesh_vertadr[k]
    b = m.mesh_faceadr[k]
    points = (
        m.mesh_vert[a : a + m.mesh_vertnum[k]].astype(float)
        @ d.geom_xmat[i].reshape(3, 3).T
        + d.geom_xpos[i]
    )
    faces = m.mesh_face[b : b + m.mesh_facenum[k]].copy()
    geom = fcl.BVHModel()
    geom.beginModel(len(faces), len(points))
    geom.addSubModel(points, faces)
    geom.endModel()
    return fcl.CollisionObject(geom), points[faces]


def cross(a, b):
    # Strictly interior segment-triangle witness. Excludes coplanar touches.
    v, e, f = b[0], b[1] - b[0], b[2] - b[0]
    for x, y in zip(a, np.roll(a, -1, axis=0), strict=True):
        H = np.column_stack([y - x, -e, -f])
        if abs(np.linalg.det(H)) < 1e-18:
            continue
        t, u, w = np.linalg.solve(H, v - x)
        if min(t, 1 - t, u, w, 1 - u - w) > 1e-8:
            return x + t * (y - x)
    return None


def measure(m, d, side, rib):
    a, X = rib
    b, Y = mesh(m, d, "scapula_" + side)
    res = fcl.CollisionResult()
    fcl.collide(
        a, b, fcl.CollisionRequest(num_max_contacts=10000, enable_contact=True), res
    )
    points = []
    for hit in res.contacts:
        l, r = X[hit.b1], Y[hit.b2]
        p = cross(l, r)
        if p is None:
            p = cross(r, l)
        if p is not None:
            points.append(p)
    dist = fcl.distance(a, b, fcl.DistanceRequest(), fcl.DistanceResult())
    hull = mj.mj_geomDistance(
        m, d, m.geom("torso_geom_13").id, m.geom("scapula_" + side).id, 1.0, None
    )
    span = 0
    if points:
        span = np.linalg.norm(np.ptp(points, axis=0))
    from surface_distance import nearest

    exact, _, _ = nearest(X, Y)
    if abs(exact - (0 if res.contacts else dist)) > 1e-8:
        raise ValueError(("distance", exact, dist))
    return {
        "side": side,
        "independent_mm": 1000 * exact,
        "pairs": len(res.contacts),
        "strict": len(points),
        "aabb_diag_mm": 1000 * span,
        "mesh_gap_mm": 0 if res.contacts else 1000 * dist,
        "hull_gap_mm": 1000 * hull,
    }


def run(folder):
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    ref = mj.MjData(link.m)
    for deg in (0, 5, 15, 30, 45, 60, 75, 90):
        q = {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
        link.forward(ref, q)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                q[n] = ref.joint(n).qpos[0]
        ex.forward(d, q)
        rib = mesh(ex.m, d, "torso_geom_13")
        for side in "rl":
            yield {"angle": deg, **measure(ex.m, d, side, rib)}


if __name__ == "__main__":
    save(Path(sys.argv[2]), "rib", list(run(Path(sys.argv[1]))))
