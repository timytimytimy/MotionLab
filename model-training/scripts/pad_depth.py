"""Bound available indentation by the registered phalanx mesh, in mm."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import shapes
from native_report import save
from probe_mp import fixture, reference


def bound(tri, radius, upper, levels=8):
    """Prune only by a separating box or an existing upper bound."""
    if not np.isfinite(upper) or radius <= 0 or not np.isfinite(tri).all():
        raise ValueError("invalid input")
    for level in range(levels + 1):
        uv = tri[:, :, :2]
        nearest = np.maximum(0, np.maximum(uv.min(1), -uv.max(1)))
        tri = tri[
            (np.linalg.norm(nearest, axis=1) <= radius + 1e-9)
            & (tri[:, :, 2].min(1) <= upper + 1e-7)
        ]
        if not len(tri):
            raise ValueError("inconsistent ray")
        lower = tri[:, :, 2].min()
        if level == levels or upper - lower < 0.001:
            return lower
        a, b, c = tri.transpose(1, 0, 2)
        ab, bc, ac = (a + b) / 2, (b + c) / 2, (a + c) / 2
        tri = np.concatenate(
            [
                np.stack(v, axis=1)
                for v in [(a, ab, ac), (b, ab, bc), (c, ac, bc), (ab, bc, ac)]
            ]
        )


def measure(m, k):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    body = m.body(f"{k}midph_r").id
    (pad,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    (bone,) = [g for g in shapes(m, body) if g.type[0] == mj.mjtGeom.mjGEOM_MESH]
    axis = d.geom_xmat[pad].reshape(3, 3)[:, 2].copy()
    center = d.geom_xpos[pad].copy()
    j = d.joint(f"mcp{k}_flexion_r")
    n = np.cross(j.xaxis, center - j.xanchor)
    n -= axis * (axis @ n)
    n /= np.linalg.norm(n)
    origin = center + n * m.geom_size[pad, 0]
    mesh = bone.dataid[0]
    start = m.mesh_vertadr[mesh]
    pts = m.mesh_vert[start : start + m.mesh_vertnum[mesh]].astype(float)
    world = pts @ d.geom_xmat[bone.id].reshape(3, 3).T + d.geom_xpos[bone.id]
    lower = 1000 * ((origin - world) @ n).min()
    if lower <= -10:
        raise ValueError("outside ray origin")
    offset = np.cross(n, axis)

    def ray(u, v):
        p = origin + 0.01 * n + 0.001 * (u * axis + v * offset)
        t = mj.mj_rayMesh(m, d, bone.id, p, -n)
        return 1000 * t - 10 if t >= 0 else np.inf

    best = ray(0, 0)
    for radius in np.linspace(0.1, 1.9, 19):
        for theta in np.arange(180) * np.pi / 90:
            best = min(best, ray(radius * np.cos(theta), radius * np.sin(theta)))
    off = m.mesh_faceadr[mesh]
    faces = m.mesh_face[off : off + m.mesh_facenum[mesh]]
    local = 1000 * (world - origin) @ np.column_stack([axis, offset, -n])
    return bound(local[faces], 1.9, best), ray(0, 0), best


def classify(depth, lower, upper):
    if not np.isfinite([depth, lower, upper]).all() or upper < lower - 1e-6:
        raise ValueError("bounds")
    if depth < lower - 1e-6:
        return "clear"
    if depth > upper + 1e-6:
        return "beyond"
    return "unresolved"


def report(x):
    m = fixture(False, True)
    for k, row in enumerate(x, 2):
        lo, center, hi = measure(m, k)
        status = [classify(v, lo, hi) for v in row]
        yield {
            "digit": k,
            "lower_mm": lo,
            "axis_mm": center,
            "ray_mm": hi,
            "clear": status.count("clear"),
            "beyond": status.count("beyond"),
            "unknown": status.count("unresolved"),
        }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "pad", list(report(reference(Path(sys.argv[1])))))
