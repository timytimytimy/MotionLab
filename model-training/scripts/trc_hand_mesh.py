"""Independent triangle crossing checks between different digits and against the rod."""

from itertools import combinations

import fcl
import mujoco as mj
import numpy as np
from bone_rod import certificate
from digit_inertia import shapes
from rib_blade import cross
from trc_touch import finger


def geometry(m, d, body):
    (g,) = [x for x in shapes(m, body) if x.type[0] == mj.mjtGeom.mjGEOM_MESH]
    k = g.dataid[0]
    i, j = m.mesh_vertadr[k], m.mesh_faceadr[k]
    v = (
        m.mesh_vert[i : i + m.mesh_vertnum[k]].astype(float)
        @ d.geom_xmat[g.id].reshape(3, 3).T
        + d.geom_xpos[g.id]
    )
    t = m.mesh_face[j : j + m.mesh_facenum[k]].copy()
    b = fcl.BVHModel()
    b.beginModel(len(t), len(v))
    b.addSubModel(v, t)
    b.endModel()
    return fcl.CollisionObject(b), v[t], v


def audit(m, d, s):
    bar = d.geom("bar_load")
    R = bar.xmat.reshape(3, 3)
    names = ["firstmc", "proximal_thumb", "distal_thumb"] + [
        f"{i}{part}ph" for i in range(2, 6) for part in ("prox", "mid", "dist")
    ]
    bodies = {a + "_" + s: geometry(m, d, m.body(a + "_" + s).id) for a in names}
    if len(bodies) != 15:
        raise ValueError("mesh coverage")
    bounds = [
        certificate((v - bar.xpos) @ R, *m.geom_size[bar.id, :2])
        for _, _, v in bodies.values()
    ]
    hits, witnesses, distances = [], [], []
    for a, b in combinations(bodies, 2):
        if finger(a) == finger(b):
            continue
        A, X, _ = bodies[a]
        B, Y, _ = bodies[b]
        result = fcl.CollisionResult()
        fcl.collide(
            A,
            B,
            fcl.CollisionRequest(num_max_contacts=1000, enable_contact=True),
            result,
        )
        dist = fcl.distance(A, B, fcl.DistanceRequest(), fcl.DistanceResult())
        if not np.isfinite(dist) or bool(result.is_collision) != (dist < 0):
            raise ValueError("mesh query")
        distances.append(dist)
        if result.is_collision:
            hits.append(a + "/" + b)
            for hit in result.contacts:
                x, y = X[hit.b1], Y[hit.b2]
                if cross(x, y) is not None or cross(y, x) is not None:
                    witnesses.append(hits[-1])
                    break
    if len(distances) != 90:
        raise ValueError("pair count")
    return {
        "mesh_pairs": len(distances),
        "hits": len(hits),
        "crossings": len(witnesses),
        "pairs": " ".join(hits),
        "strict": " ".join(witnesses),
        "min_clear_mm": 1000 * min(distances) if not hits else None,
        "rod_lower_mm": 1000 * min(x[1] for x in bounds),
        "rod_vertex_mm": 1000 * min(x[0] for x in bounds),
    }
