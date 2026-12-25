"""Identify the medial toe chain. Geometry only, no artificial inertia."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture, independent, project
from digit_inertia import matrix
from native_report import save
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def components(m, side, *, topology=False):
    g = m.geom(side + "_bofoot")
    k = g.dataid[0]
    start = m.mesh_vertadr[k]
    pts = m.mesh_vert[start : start + m.mesh_vertnum[k]] @ rotation(g.quat).T + g.pos
    first = m.mesh_faceadr[k]
    f = m.mesh_face[first : first + m.mesh_facenum[k]]
    if topology:
        pairs = np.column_stack([f.ravel(), np.roll(f, 1, 1).ravel()])
        counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)[1]
        return int((counts == 1).sum()), int((counts > 2).sum())
    edges = coo_matrix(
        (np.ones(f.size), (f.ravel(), np.roll(f, 1, 1).ravel())),
        shape=(len(pts), len(pts)),
    )
    n, labels = connected_components(edges, directed=False)
    if n != 14:
        raise ValueError("unexpected phalanges")
    pieces = [pts[labels == i] for i in range(n)]
    sign = 1 if side == "r" else -1
    pieces.sort(key=lambda p: sign * p[:, 2].mean())
    if max((sign * p[:, 2]).mean() for p in pieces[:2]) >= min(
        (sign * p[:, 2]).mean() for p in pieces[2:]
    ):
        raise ValueError("medial order")
    return pieces


def mass(m, side):
    b = m.body("toes_" + side)
    P = rotation(b.iquat)
    covariance = P @ np.diag(b.inertia.sum() / 2 - b.inertia) @ P.T / b.mass[0]
    parts = components(m, side)
    points = np.vstack(parts)
    lo, hi = points[:, 1].min(), points[:, 1].max()
    for i in np.flatnonzero((m.geom_bodyid == b.id) & (m.geom_contype != 0)):
        g = m.geom(i)
        if g.type[0] != mj.mjtGeom.mjGEOM_CAPSULE:
            raise ValueError("shape")
        extent = g.size[0] + abs(rotation(g.quat)[1, 2]) * g.size[1]
        lo = min(lo, g.pos[1] - extent)
        hi = max(hi, g.pos[1] + extent)
    bound = (hi - b.ipos[1]) * (b.ipos[1] - lo)
    if bound <= 0:
        raise ValueError("COM outside")
    return {
        "side": side,
        "components": len(parts),
        "mass_g": 1000 * b.mass[0],
        "min_y_mm": lo * 1000,
        "max_y_mm": hi * 1000,
        "com_y_mm": b.ipos[1] * 1000,
        "required_variance_mm2": 1e6 * covariance[1, 1],
        "upper_mm2": 1e6 * bound,
        "ratio": covariance[1, 1] / bound,
    }


class Split:
    def __init__(self, m, side):
        self.m = m
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        j = m.joint("mtp_angle_" + side)
        self.axis = j.axis.copy()
        self.range = j.range.copy()
        np.testing.assert_array_equal(j.pos, 0)
        toe = m.body("toes_" + side).id
        self.parts = components(m, side)
        self.ids = []
        self.paths = []
        for i, key in enumerate(["fhl", "ehl", "fdl", "edl"]):
            a = m.actuator(key + "_" + side)
            self.ids.append(a.id)
            t = a.trnid[0]
            idx = np.arange(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
            if not np.all(m.wrap_type[idx] == mj.mjtWrap.mjWRAP_SITE):
                raise ValueError("wrap")
            ids = m.wrap_objid[idx]
            mask = m.site_bodyid[ids] == toe
            if not mask[-1] or mask[0] or np.any(mask[:-1] & ~mask[1:]):
                raise ValueError("path")
            p = (d.site_xpos[ids] - d.xpos[toe]) @ d.xmat[toe].reshape(3, 3)
            nearest = np.argmin(
                [np.linalg.norm(part - p[-1], axis=1).min() for part in self.parts]
            )
            if (nearest < 2) != (i < 2):
                raise ValueError("terminal site disagrees")
            self.paths.append((p, mask))
        self.joint = j

    def evaluate(self, q):
        if np.shape(q) != (2,) or not np.all(
            (q >= self.range[0]) & (q <= self.range[1])
        ):
            raise ValueError("angle")
        rot = Rotation.from_rotvec(q[:, None] * self.axis).as_matrix()
        L = np.zeros(4)
        A = np.zeros((4, 2))
        for i, (p, mask) in enumerate(self.paths):
            x = p.copy()
            x[mask] = p[mask] @ rot[i // 2].T
            v = np.diff(x, axis=0)
            L[i] = np.linalg.norm(v, axis=1).sum()
            a = mask.argmax()
            A[i, i // 2] = (
                -np.cross(self.axis, x[a]) @ v[a - 1] / np.linalg.norm(v[a - 1])
            )
        return L, A

    def audit(self, side):
        for h in [-25, 0, 25]:
            for t in [-25, 0, 25]:
                q = np.deg2rad([h, t])
                L, A = self.evaluate(q)
                fd = np.column_stack(
                    [
                        (self.evaluate(q - v)[0] - self.evaluate(q + v)[0]) / 2e-6
                        for v in np.eye(2) * 1e-6
                    ]
                )
                ref = []
                for x in q:
                    self.d.qpos[self.joint.qposadr[0]] = x
                    mj.mj_forward(self.m, self.d)
                    ref.append(self.d.actuator_length[self.ids].copy())
                expected = np.r_[ref[0][:2], ref[1][2:]]
                yield {
                    "side": side,
                    "hallux_deg": h,
                    "others_deg": t,
                    "length_error_mm": abs(expected - L).max() * 1000,
                    "fd_error_mm": abs(A - fd).max() * 1000,
                    "fhl_mm": A[0, 0] * 1000,
                    "ehl_mm": A[1, 0] * 1000,
                    "fdl_mm": A[2, 1] * 1000,
                    "edl_mm": A[3, 1] * 1000,
                    "rank": np.linalg.matrix_rank(A),
                    "bidirectional": int(np.all((A.max(0) > 0) & (A.min(0) < 0))),
                }


def compiler_audit(spec, m):
    floor = spec.compiler.boundinertia
    try:
        spec.compiler.boundinertia = 0
        alt = spec.compile()
    finally:
        spec.compiler.boundinertia = floor
    np.testing.assert_array_equal(m.body_mass, alt.body_mass)
    np.testing.assert_array_equal(m.body_ipos, alt.body_ipos)
    rows = []
    for i in np.flatnonzero((m.body_inertia != alt.body_inertia).any(1)):
        rows.append(
            {
                "body": m.body(i).name,
                "mass_kg": m.body_mass[i],
                "source_min": alt.body_inertia[i].min(),
                "source_max": alt.body_inertia[i].max(),
                "host_min": m.body_inertia[i].min(),
                "host_max": m.body_inertia[i].max(),
            }
        )
    return rows, alt


def joint_audit(m, alt):
    def diagonal(model):
        d = mj.MjData(model)
        B = project(model, d)
        return matrix(model, d, B).diagonal(), (B**2).T @ model.dof_armature

    total, A = diagonal(m)
    base, A2 = diagonal(alt)
    np.testing.assert_array_equal(A, A2)
    for i, j in enumerate(independent(m)):
        yield {
            "joint": m.joint(j).name,
            "total": total[i],
            "armature": A[i],
            "compiled_delta": total[i] - base[i],
            "fraction": A[i] / total[i],
        }


def effective(m, side):
    row = mass(m, side)
    b = m.body("toes_" + side)
    j = m.joint("mtp_angle_" + side)
    axis = rotation(b.iquat).T @ j.axis
    physical = (axis**2) @ b.inertia + b.mass[0] * np.linalg.norm(
        np.cross(j.axis, b.ipos - j.pos)
    ) ** 2
    extra = m.dof_armature[j.dofadr[0]]
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    i = j.dofadr[0]
    np.testing.assert_allclose(physical + extra, M[i, i], rtol=0, atol=1e-12)
    boundary, nonmanifold = components(m, side, topology=True)
    return row | {
        "open_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "axis_inertia": physical,
        "armature": extra,
        "fraction": extra / M[i, i],
    }


if __name__ == "__main__":
    spec = fixture()
    m = spec.compile()
    out = Path(sys.argv[1])
    changes, alt = compiler_audit(spec, m)
    save(out, "joint_inertia", list(joint_audit(m, alt)))
    save(out, "affected", changes)
    save(
        out,
        "mass",
        [
            {"mode": tag, **effective(model, side)}
            for tag, model in [("host", m), ("without_floor", alt)]
            for side in "rl"
        ],
    )
    save(out, "toe", [row for s in "rl" for row in Split(m, s).audit(s)])
