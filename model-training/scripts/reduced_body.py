"""Acceleration-level diagnostic, no contact solver. Float the root and eliminate all dependents."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_variant import AC, SC
from dn_case import Case
from exact_joints import Exact
from mechanics import arms
from moving_routes import Routes
from source_envelope import install


def evaluate(ex, d, q, u):
    m = ex.m
    B = ex.forward(d, q)
    P = np.column_stack([np.eye(m.nv)[:, :6], B])
    c = np.zeros(m.nv)
    for k, j in enumerate(m.eq_obj2id):
        if j < 0:
            continue
        row = m.joint(int(m.eq_obj1id[k]))
        if row.name in ex.curves:
            continue
        master = m.joint(int(j)).name
        x = q.get(master, 0.0)
        a, b, e = m.eq_data[k, 2:5]
        c[row.dofadr[0]] = (2 * a + 6 * b * x + 12 * e * x * x) * u[
            6 + ex.names.index(master)
        ] ** 2
    for n, (master, f) in ex.curves.items():
        x = os.Vector(1, q.get(master, 0.0))
        c[m.joint(n).dofadr[0]] = (
            f.calcDerivative([0, 0], x) * u[6 + ex.names.index(master)] ** 2
        )
    d.qvel[:] = P @ u
    mj.mj_forward(m, d)
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    return P, c, M


def probe(folder, lib, free):
    ex = Exact(folder, free_shoulders=free)
    install(ex)
    m = ex.m
    d = mj.MjData(m)
    routes = Routes(m, folder / "mob7.osim")
    case = Case(folder, lib)
    idx = [m.actuator(n).id for n in case.names]
    rng = np.random.default_rng(108)
    for i, knee in enumerate(np.linspace(0.02, 2.09, 21)):
        q = {
            "flex_extension": -0.05,
            "lat_bending": 0.01,
            "T12_L1_FE": 0.12,
            "T12_L1_LB": -0.03,
        }
        for s in "rl":
            for n, x in [
                ("knee_angle", knee),
                ("hip_flexion", 0.7 * knee),
                ("flexion", 0.42),
                ("deviation", 0.12),
                ("shoulder_elv", 0.85),
                ("elv_angle", 0.4),
                ("elbow_flex", 0.55),
            ]:
                q[n + "_" + s] = x
            if free:
                for n in SC + AC:
                    j = n + "_" + s
                    q[j] = m.joint(j).range.mean()
        u = rng.normal(size=len(ex.names) + 6)
        u[:6] = 0
        h = 1e-5

        def shifted(t):
            return ex.forward(
                d, {n: q.get(n, 0.0) + t * v for n, v in zip(ex.names, u[6:])}
            )

        fd = (shifted(h) - shifted(-h)) @ u[6:] / (2 * h)
        P, c, M = evaluate(ex, d, q, u)
        routes.apply(m, d)
        R = arms(m, d, P)[idx]
        L = d.actuator_length[idx].copy()
        # One elastic step after 250 ms at fixed length; do not claim history continuity.
        state = case.t["lopt"].copy()
        for _ in range(250):
            state, F, _ = case.step(L, state, 0.3, 0.001)
        state, F, _ = case.step(L + 0.001 * d.actuator_velocity[idx], state, 0.3, 0.001)
        tau = R.T @ F
        ext = np.zeros(m.nv)
        for side in "rl":
            b = m.body("capitate_" + side).id
            mj.mj_applyFT(m, d, [0.0, 0.0, -98.1], np.zeros(3), d.xpos[b], b, ext)
        H = P.T @ M @ P
        rhs = tau + P.T @ (ext + d.qfrc_passive - d.qfrc_bias - M @ c)
        a = np.linalg.solve(H, rhs)
        d.qacc[:] = P @ a + c
        rne = np.empty(m.nv)
        mj.mj_rne(m, d, 1, rne)
        # RNE excludes joint armature.
        residual = P.T @ (rne + m.dof_armature * d.qacc - ext - d.qfrc_passive) - tau
        column = 6 + ex.names.index("T12_L1_FE")
        influence = np.linalg.solve(H, np.eye(len(u))[column])
        contributions = (R @ influence) * F
        passive_acc = influence @ P.T @ d.qfrc_passive
        load_acc = influence @ P.T @ ext
        inertial_acc = -influence @ P.T @ (d.qfrc_bias + M @ c)
        np.testing.assert_allclose(
            a[column],
            contributions.sum() + passive_acc + load_acc + inertial_acc,
            atol=1e-8,
        )
        top = int(np.argmax(abs(contributions)))
        yield dict(
            t12_top=case.names[top],
            t12_top_acc=contributions[top],
            t12_muscle=contributions.sum(),
            t12_load=load_acc,
            t12_passive=passive_acc,
            t12_inertia=inertial_acc,
            peak_dof=ex.names[int(np.argmax(abs(a[6:])))],
            free=free,
            knee=knee,
            dofs=len(u),
            curvature_error=max(abs(c - fd)),
            omitted_bias=max(abs(P.T @ M @ c)),
            lambda_min=np.linalg.eigvalsh(H)[0],
            power_W=abs(u @ tau + F @ d.actuator_velocity[idx]),
            residual=max(abs(residual)),
            max_force_N=max(abs(F)),
            peak_channel=case.names[int(np.argmax(abs(F)))],
            t12_acc=a[6 + ex.names.index("T12_L1_FE")],
            peak_acc=max(abs(a[6:])),
        )


if __name__ == "__main__":
    for free in (False, True):
        for r in probe(Path(sys.argv[1]), sys.argv[2], free):
            print(json.dumps(r, allow_nan=False), flush=True)
