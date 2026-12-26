"""All-sample mesh vs cylinder test, independent of the tissue collision shapes."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import shapes
from native_report import save
from scipy.spatial import ConvexHull


def bound(x, radius):
    # All triangles project inside the convex hull. Minimum distance to the
    # planar hull gives a guaranteed lower bound, including the cylinder caps.
    hull = ConvexHull(x)
    if max(hull.equations[:, 2]) <= 0:
        return -radius
    a = x[hull.vertices]
    e = np.roll(a, -1, axis=0) - a
    u = np.clip(-np.sum(a * e, axis=1) / np.sum(e * e, axis=1), 0, 1)
    return np.min(np.linalg.norm(a + e * u[:, None], axis=1)) - radius


def audit(m, folder, label):
    d = mj.MjData(m)
    names = ["firstmc", "proximal_thumb", "distal_thumb"] + [
        f"{i}{p}ph" for i in range(2, 6) for p in ("prox", "mid", "dist")
    ]
    bar = m.geom("bar_load").id
    with np.load(folder / f"{label}.npz", allow_pickle=False) as z:
        if z["allow_training"] or z["q"].shape != (
            (417 if label == "old" else 501),
            m.nq,
        ):
            raise ValueError("identity")
        q = z["q"]
    vertices = {}
    for name in names:
        for side in "lr":
            body = m.body(name + "_" + side).id
            (g,) = [g for g in shapes(m, body) if g.type[0] == mj.mjtGeom.mjGEOM_MESH]
            i = g.dataid[0]
            a = m.mesh_vertadr[i]
            v = m.mesh_vert[a : a + m.mesh_vertnum[i]].astype(float)
            vertices[g.id] = v[ConvexHull(v).vertices]
    best = {g: (float("inf"), None) for g in vertices}
    for i, pose in enumerate(q):
        d.qpos[:] = pose
        mj.mj_fwdPosition(m, d)
        R = d.geom_xmat[bar].reshape(3, 3)[:, :2]
        for g, pts in vertices.items():
            x = (
                pts @ (d.geom_xmat[g].reshape(3, 3).T @ R)
                + (d.geom_xpos[g] - d.geom_xpos[bar]) @ R
            )
            gap = 1000 * bound(x, m.geom_size[bar, 0])
            if not np.isfinite(gap):
                raise ValueError("projection")
            best[g] = min(best[g], (gap, i / 2))
    for g, (v, t) in best.items():
        yield {
            "mode": label,
            "frame": 654,
            "kg": 20,
            "body": m.body(m.geom_bodyid[g]).name,
            "samples": len(q),
            "min_lower_mm": v,
            "at_ms": t,
        }


if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:3])
    model = mj.MjModel.from_binary_path(str(data / "view.mjb"))
    save(
        out,
        "rod_bound",
        [row for label in ("old", "new") for row in audit(model, data, label)],
    )
