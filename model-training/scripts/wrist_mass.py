"""Remove only geometrical guide mass on experimental copies. SI inertial closure."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture
from native_report import save
from scipy.spatial.transform import Rotation


def exclude(spec):
    for side in "rl":
        b = spec.body("lunate_" + side)
        if b.explicitinertial:
            raise ValueError("review explicit inertia")
        g = [x for x in b.geoms if "_wrap" in x.name]
        if len(g) != 14 or any(x.contype or x.conaffinity for x in g):
            raise ValueError("guide inventory")
        for x in g:
            x.mass = 0


def tensor(q, e):
    R = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    return R @ np.diag(e) @ R.T


def parallel(p):
    return p @ p * np.eye(3) - np.outer(p, p)


def spatial(m, i):
    b = m.body(i)
    mass = b.mass[0]
    return np.r_[
        mass,
        mass * b.ipos,
        (tensor(b.iquat, b.inertia) + mass * parallel(b.ipos)).flatten(),
    ]


def audit(m, u, evidence):
    for side in "rl":
        i = m.body("lunate_" + side).id
        moments = np.zeros(13)
        for k in np.flatnonzero(m.geom_bodyid == i):
            g = m.geom(k)
            if "_wrap" not in g.name:
                continue
            r, h, _ = g.size
            if g.type[0] == mj.mjtGeom.mjGEOM_SPHERE:
                mass = 1000 * 4 * np.pi * r**3 / 3
                diag = np.ones(3) * 2 * r * r / 5
            elif g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
                mass = 1000 * np.pi * r * r * 2 * h
                diag = np.array([(3 * r * r + 4 * h * h) / 12] * 2 + [r * r / 2])
            else:
                raise ValueError(g.name)
            moments += (
                mass
                * np.r_[1, g.pos, (tensor(g.quat, diag) + parallel(g.pos)).flatten()]
            )
            yield dict(name=g.name, grams=mass * 1000)
        predicted = spatial(u, i) + moments
        np.testing.assert_allclose(
            spatial(m, i)[:4], predicted[:4], rtol=1e-10, atol=1e-13
        )
        target = predicted[4:].reshape(3, 3) - predicted[0] * parallel(
            predicted[1:4] / predicted[0]
        )
        vals, vec, q = np.empty(3), np.empty(9), np.empty(4)
        mj.mju_eig3(vals, vec, q, target.flatten())
        native = tensor(m.body_iquat[i], m.body_inertia[i])
        np.testing.assert_allclose(native, tensor(q, vals), rtol=1e-10, atol=1e-13)
        evidence.append(
            dict(
                side=side,
                analytic_error=max(abs((native - target).flatten())),
                compiler_error=max(abs((native - tensor(q, vals)).flatten())),
                guide_kg=moments[0],
            )
        )


def cases(m, u, N=64):
    d, e = mj.MjData(m), mj.MjData(u)
    rng = np.random.default_rng(301)
    ids = [
        m.joint(n + "_" + side).dofadr[0]
        for n in ("deviation", "flexion")
        for side in "rl"
    ]
    for k in range(N + 1):
        for side in "rl":
            for n in ("deviation", "flexion", "pro_sup", "elbow_flex", "shoulder_elv"):
                name = n + "_" + side
                d.joint(name).qpos[0] = rng.uniform(*m.joint(name).range) if k else 0
        e.qpos[:] = d.qpos
        from mechanics import project

        B = project(m, d)
        project(u, e)
        d.qvel[:] = e.qvel[:] = B @ rng.normal(size=B.shape[1])
        d.act[:] = e.act[:] = 0.3
        mj.mj_forward(m, d)
        mj.mj_forward(u, e)
        errors = {}
        for n in ("site_xpos", "geom_xpos", "actuator_length"):
            np.testing.assert_array_equal(getattr(d, n), getattr(e, n))
        for n in (
            "actuator_velocity",
            "actuator_moment",
            "qfrc_actuator",
        ):
            errors[n] = np.max(abs(getattr(d, n) - getattr(e, n)))
            assert errors[n] < (1e-8 if n == "qfrc_actuator" else 1e-10), errors
        inertia = []
        for body, data in [(m, d), (u, e)]:
            cols = []
            for j in ids:
                v = np.eye(m.nv)[j]
                out = np.zeros(m.nv)
                mj.mj_mulM(body, data, out, v)
                cols.append(out[j])
            inertia.append(np.array(cols))
        d.qvel[:] = e.qvel[:] = 0
        mj.mj_forward(m, d)
        mj.mj_forward(u, e)
        yield dict(
            sample=k,
            **errors,
            gravity_wrist_Nm=max(abs(d.qfrc_bias[ids] - e.qfrc_bias[ids])),
            gravity_shoulder_Nm=max(
                abs(
                    d.joint("shoulder_elv_" + s).qfrc_bias[0]
                    - e.joint("shoulder_elv_" + s).qfrc_bias[0]
                )
                for s in "rl"
            ),
            max_relative_inertia_drop=max(1 - inertia[1] / inertia[0]),
        )


if __name__ == "__main__":
    s = fixture()
    m = s.compile()
    exclude(s)
    u = s.compile()
    dst = Path(sys.argv[1])
    # The source clamps each principal moment. Use separate, unstepped models
    # to inspect the compiler's inferred raw mass properties.
    raw = fixture()
    raw.compiler.boundinertia = 0
    before = raw.compile()
    exclude(raw)
    after = raw.compile()
    evidence = []
    save(dst, "wrist", list(audit(before, after, evidence)))
    save(dst, "closure", evidence)
    save(
        dst,
        "floor",
        [
            dict(
                name=m.body(i).name,
                mass=m.body_mass[i],
                clamped=int(sum(m.body_inertia[i] != before.body_inertia[i])),
                at_floor=int(sum(m.body_inertia[i] == s.compiler.boundinertia)),
                explicit=s.body(m.body(i).name).explicitinertial,
                raw_min=min(before.body_inertia[i]),
                compiled_min=min(m.body_inertia[i]),
            )
            for i in range(1, m.nbody)
        ],
    )
    save(dst, "motions", list(cases(m, u)))
