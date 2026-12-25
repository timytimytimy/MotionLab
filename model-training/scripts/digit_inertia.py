"""Rigid segment bounds and controlled counterfactuals, never mutate W0 assets."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture, independent, project
from native_report import save
from scipy.spatial.transform import Rotation


def fingers(m):
    for side in "rl":
        root = m.body("lunate_" + side).id
        for i in range(root + 1, m.nbody):
            j = i
            while j > root:
                j = m.body_parentid[j]
            if j == root and m.body_jntnum[i]:
                yield i


def shapes(m, i):
    return [
        m.geom(k)
        for k in np.flatnonzero(m.geom_bodyid == i)
        if "wrap" not in m.geom(k).name
    ]


def radius(m, i, g):
    p = g.pos - m.body_ipos[i]
    if g.type[0] == mj.mjtGeom.mjGEOM_MESH:
        k = g.dataid[0]
        a = m.mesh_vertadr[k]
        v = m.mesh_vert[a : a + m.mesh_vertnum[k]]
        R = Rotation.from_quat(np.roll(g.quat, -1))
        return np.linalg.norm(R.apply(v) + p, axis=1).max()
    # Compiled bounding sphere encloses each primitive.
    return np.linalg.norm(p) + m.geom_rbound[g.id]


def bounds(m, raw):
    for i in fingers(m):
        r = max(radius(m, i, g) for g in shapes(m, i))
        b = m.body(i)
        yield dict(
            name=b.name,
            grams=1000 * m.body_mass[i],
            enclosing_mm=1000 * r,
            required_mm=1000 * np.sqrt(sum(b.inertia) / (2 * m.body_mass[i])),
            trace_ratio=sum(b.inertia) / (2 * m.body_mass[i] * r * r),
            raw_ratio=sum(raw.body_inertia[i]) / (2 * m.body_mass[i] * r * r),
            clamped=int(any(raw.body_inertia[i] != b.inertia)),
        )


def capsule(m, i):
    (g,) = [g for g in shapes(m, i) if g.type[0] == mj.mjtGeom.mjGEOM_CAPSULE]
    r, h = g.size[:2]
    mc = m.body_mass[i] * 2 * h / (2 * h + 4 * r / 3)
    ms = m.body_mass[i] - mc
    axial = mc * r * r / 2 + ms * 2 * r * r / 5
    transverse = mc * (r * r / 4 + h * h / 3) + ms * (
        2 * r * r / 5 + h * h + 3 * h * r / 4
    )
    return g, np.array([transverse, transverse, axial])


def change(m, geometry, rotors):
    for i in fingers(m):
        if geometry:
            g, moments = capsule(m, i)
            m.body_ipos[i] = g.pos
            m.body_iquat[i] = g.quat
            m.body_inertia[i] = moments
        if not rotors:
            m.dof_armature[m.dof_bodyid == i] = 0
    mj.mj_setConst(m, mj.MjData(m))


def matrix(m, d, B):
    M = np.zeros((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    # Independent kinetic energy from body Jacobians, including joint armature once.
    V = np.diag(m.dof_armature)
    for i in range(1, m.nbody):
        a, b = np.zeros((2, 3, m.nv))
        mj.mj_jacBodyCom(m, d, a, b, i)
        w = d.ximat[i].reshape(3, 3).T @ b
        V += m.body_mass[i] * a.T @ a + w.T @ (m.body_inertia[i, :, None] * w)
    np.testing.assert_allclose(V, M, atol=1e-12, rtol=1e-11)
    return B.T @ M @ B


def response(m, tag, N=16):
    rng = np.random.default_rng(311)
    d = mj.MjData(m)
    idx = list(independent(m))
    digits = list(fingers(m))
    for k in range(N + 1):
        for j in idx:
            if k and m.jnt_bodyid[j] in digits:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
        B = project(m, d)
        mj.mj_forward(m, d)
        M = matrix(m, d, B)
        for i in digits:
            if m.body_jntnum[i] != 1 or i in m.body_parentid:
                continue
            j = m.body_jntadr[i]
            c = idx.index(j)
            g, _ = capsule(m, i)
            # Distal capsule end, unit tangent along distal flexion velocity.
            ends = (
                d.geom_xpos[g.id]
                + np.array([[-1], [1]])
                * g.size[1]
                * d.geom_xmat[g.id].reshape(3, 3)[:, 2]
            )
            p = ends[np.linalg.norm(ends - d.xanchor[j], axis=1).argmax()]
            jac = np.empty((3, m.nv))
            mj.mj_jac(m, d, jac, None, p, i)
            J = jac @ B
            v = J[:, c]
            a = v @ J / np.linalg.norm(v)
            inv = a @ np.linalg.solve(M, a)
            yield dict(
                mode=tag,
                sample=k,
                name=m.body(i).name,
                locked_I=M[c, c],
                armature=m.dof_armature[m.jnt_dofadr[j]],
                tangent_mass_g=1000 / inv,
            )


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True, parents=True)
    s = fixture()
    host = s.compile()
    s.compiler.boundinertia = 0
    save(dst, "bounds", list(bounds(host, s.compile())))
    rows = []
    for geo, rot, tag in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "shape_no_rotor"),
    ]:
        m = fixture().compile()
        change(m, geo, rot)
        rows.extend(response(m, tag))
    save(dst, "response", rows)
