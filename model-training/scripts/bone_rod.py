"""One-sided certificate: a mesh vertex strictly inside the finite rod."""

import sys
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change, fingers, shapes
from floor_grip import initial, model
from native_report import save
from scipy.spatial import ConvexHull, QhullError


def sdf(points, radius, half):
    d = np.column_stack(
        (np.linalg.norm(points[:, :2], axis=1) - radius, abs(points[:, 2]) - half)
    )
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)


def certificate(x, r, h):
    # A positive separating-plane bound applies to every triangle, even on an open mesh.
    rad2 = np.einsum("ij,ij->i", x[:, :2], x[:, :2])
    k = rad2.argmin()
    mag = np.sqrt(rad2[k])
    lower = -r if not mag else np.min(x[:, :2] @ (x[k, :2] / mag)) - r
    end = max(x[:, 2].min() - h, -h - x[:, 2].max())
    lower = max(lower, end)
    if lower <= 0 and mag > r and len(x) >= 3:
        try:
            v = x[ConvexHull(x[:, :2]).vertices, :2]
            e = np.roll(v, -1, axis=0) - v
            t = np.clip(-(e * v).sum(1) / (e * e).sum(1), 0, 1)
            p = v + t[:, None] * e
            y = p[np.argmin((p * p).sum(1))]
            if np.linalg.norm(y) > 0:
                lower = max(lower, np.min(x[:, :2] @ (y / np.linalg.norm(y))) - r)
        except QhullError:
            pass  # no extra separation certificate for a degenerate projection
    if np.max(abs(x[:, 2])) <= h - r:
        return mag - r, lower
    return sdf(x, r, h).min(), lower


class Rod:
    def __init__(self, m):
        self.rod = m.geom("rod").id
        self.size = m.geom_size[self.rod, :2]
        self.mesh = {}
        for i in fingers(m):
            (g,) = [g for g in shapes(m, i) if g.type[0] == mj.mjtGeom.mjGEOM_MESH]
            k = g.dataid[0]
            off = m.mesh_vertadr[k]
            self.mesh[g.id] = m.mesh_vert[off : off + m.mesh_vertnum[k]].astype(float)
        if len(self.mesh) != 15:
            raise ValueError("mesh inventory")

    def distances(self, d):
        R = d.geom_xmat[self.rod].reshape(3, 3)
        origin = d.geom_xpos[self.rod]
        for i, verts in self.mesh.items():
            local = d.geom_xmat[i].reshape(3, 3).T @ R
            x = verts @ local + (d.geom_xpos[i] - origin) @ R
            yield i, *certificate(x, *self.size)


def gate(interval, rows, side, mode, ms):
    """For one complete, single-hand 300 ms bench interval only."""
    group = [
        r
        for r in rows
        if r["side"] == side and r["mode"] == mode and float(r["ms"]) == ms
    ]
    expected = {
        f"{name}_{side}"
        for name in ["firstmc", "proximal_thumb", "distal_thumb"]
        + [f"{i}{part}ph" for i in range(2, 6) for part in ("prox", "mid", "dist")]
    }
    if len(group) != 15 or {r["body"] for r in group} != expected:
        raise ValueError("coverage")
    v = np.array(
        [
            [float(r[k]) for k in ("min_mm", "plane_min_mm", "uncertain_steps")]
            for r in group
        ]
    )
    if (
        not np.isfinite(v).all()
        or np.any(v[:, 1] > v[:, 0] + 1e-6)
        or np.any(v[:, 2] < 0)
    ):
        raise ValueError("certificate")
    status = (
        "intersection"
        if np.min(v[:, 0]) < 0
        else ("unknown" if np.min(v[:, 1]) <= 0 or np.any(v[:, 2]) else "separated")
    )
    if status != "separated":
        interval = replace(interval, physical=False)
    return status, interval


def probe(side, mode, ms):
    m = model(side, 5, wrist=True)
    change(m, mode in ("shape", "both"), mode in ("host", "shape"))
    m.opt.timestep = ms * 0.001
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    d = initial(m, side, 0.15)
    z = d.qpos[0]
    audit = Rod(m)
    rows = {}
    for tick in range(round(300 / ms)):
        d.qpos[0] = z
        d.qvel[0] = 0
        d.qfrc_applied[0] = m.body_subtreemass[m.jnt_bodyid[0]] * 9.81
        mj.mj_step(m, d)
        if d.warning.number.any():
            raise ValueError("solver")
        contacts = {}
        for c in d.contact:
            if audit.rod in c.geom:
                i = m.geom_bodyid[c.geom1 if c.geom2 == audit.rod else c.geom2]
                contacts[i] = max(contacts.get(i, 0.0), -1000 * c.dist)
        for g, dist, lower in audit.distances(d):
            dist *= 1000
            b = m.geom_bodyid[g]
            if not np.isfinite(dist):
                raise ValueError("nonfinite")
            if tick == 0:
                rows[g] = dict(
                    side=side,
                    mode=mode,
                    ms=ms,
                    body=m.body(b).name,
                    vertices=len(audit.mesh[g]),
                    initial_mm=dist,
                    min_mm=dist,
                    at_ms=0.0,
                    first_inside_ms=None,
                    overlap_duration_ms=0.0,
                    skin_peak_mm=0.0,
                    plane_min_mm=1000 * lower,
                    uncertain_steps=0,
                )
            a = rows[g]
            a["plane_min_mm"] = min(a["plane_min_mm"], 1000 * lower)
            if lower <= 0 <= dist:
                a["uncertain_steps"] += 1
            a["skin_peak_mm"] = max(a["skin_peak_mm"], contacts.get(b, 0))
            if dist < a["min_mm"]:
                a.update(min_mm=dist, at_ms=tick * ms)
            if dist < 0:
                if a["first_inside_ms"] is None:
                    a["first_inside_ms"] = tick * ms
                a["overlap_duration_ms"] += ms
    return list(rows.values())


if __name__ == "__main__":
    dest, side = sys.argv[1:]
    rows = []
    for mode in ("host", "both", "shape", "no_rotor"):
        for ms in (0.25, 0.5, 1.0):
            rows.extend(probe(side, mode, ms))
            save(Path(dest), "bone_" + side, rows)
