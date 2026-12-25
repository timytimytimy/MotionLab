"""Measure nonconvex shaft clearances before assigning contact reactions."""

import sys
from pathlib import Path
import numpy as np
from bar_balance import run, save, mesh, meshes, fcl, closest


def edge_point(tris):
    # Only for meshes strictly outside the projected axis, with no end-cap contact.
    if np.max(abs(tris[:, :, 2])) >= 1.1:
        raise ValueError("end-cap")
    closest(tris.reshape(-1, 3))
    a = tris.reshape(-1, 3)
    v = np.roll(tris, 1, axis=1).reshape(-1, 3) - a
    den = np.sum(v[:, :2] ** 2, axis=1)
    t = -np.sum(a[:, :2] * v[:, :2], axis=1) / np.where(den > 0, den, 1)
    pts = a + v * np.clip(t, 0, 1)[:, None]
    return pts[np.argmin(np.linalg.norm(pts[:, :2], axis=1))]


def inspect(deg, level, m, d, center, R):
    cyl = fcl.CollisionObject(fcl.Cylinder(0.0145, 2.2), fcl.Transform(R, center))
    for body, name, verts in meshes(m, d, center, R):
        if not name or body not in ("scapula_r", "scapula_l", "torso", "neck"):
            continue
        obj, tri = mesh(m, d, name)
        h = closest(verts)
        p = edge_point((tri - center) @ R)
        gap = np.linalg.norm(p[:2]) - 0.0145
        dist = fcl.distance(obj, cyl, fcl.DistanceRequest(), fcl.DistanceResult())
        yield dict(
            deg=deg,
            level=level,
            body=body,
            name=name,
            hull_mm=(np.linalg.norm(h[:2]) - 0.0145) * 1000,
            triangle_mm=1000 * gap,
            fcl_mm=dist * 1000 if dist >= 0 else None,
            fcl_overlap=int(dist < 0),
            lateral_mm=p[2] * 1000,
            hull_lateral_mm=h[2] * 1000,
        )


if __name__ == "__main__":
    folder, lib, source, out = sys.argv[1:]
    save(
        Path(out),
        "surface",
        list(run(Path(folder), lib, Path(source), geometry=inspect)),
    )
