"""Instantaneous force response on the host's polynomial constraint tangent."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture, project
from digit_inertia import matrix
from native_report import save
from toe_split import compiler_audit


def response(H, J):
    # Unit impulses at the evaluation point, in each of the three world axes.
    L = np.linalg.cholesky(H)
    v = np.linalg.solve(L, J.T)
    G = v.T @ v
    jump = np.linalg.solve(H, J.T)
    np.testing.assert_allclose(G, J @ jump, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(jump.T @ H @ jump, G, atol=1e-10, rtol=1e-10)
    if np.linalg.eigvalsh(G).min() <= 0:
        raise ValueError("singular response")
    return G


def pad(m, d, name):
    g = m.geom(name)
    if g.type[0] != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError("capsule")
    axis = d.geom_xmat[g.id].reshape(3, 3)[:, 2]
    p = (
        d.geom_xpos[g.id]
        - np.sign(axis[2]) * axis * g.size[1]
        - np.array([0, 0, g.size[0]])
    )
    J = np.zeros((3, m.nv))
    mj.mj_jac(m, d, J, None, p, g.bodyid[0])
    out = np.zeros(m.nv)
    mj.mj_applyFT(m, d, np.array([0.0, 0.0, 1.0]), np.zeros(3), p, g.bodyid[0], out)
    np.testing.assert_allclose(out, J[2], atol=1e-12, rtol=0)
    return J, p


def replace(model, alt, mode):
    if mode not in ("host", "floor_only", "rotor_only", "both"):
        raise ValueError("mode")
    for side in "rl":
        for body, joint in zip(
            ("talus", "calcn", "toes"),
            ("ankle_angle", "subtalar_angle", "mtp_angle"),
            strict=True,
        ):
            i = model.body(body + "_" + side).id
            if mode in ("floor_only", "both"):
                model.body_inertia[i] = alt.body(body + "_" + side).inertia
            if mode in ("rotor_only", "both"):
                model.dof_armature[model.joint(joint + "_" + side).dofadr[0]] = 0


def audit():
    s = fixture()
    m = s.compile()
    _, alt = compiler_audit(s, m)
    for mode in ("host", "floor_only", "rotor_only", "both"):
        # Change only the distal six bodies and their three paired axes.
        model = s.compile()
        replace(model, alt, mode)
        d = mj.MjData(model)
        mj.mj_setConst(model, d)
        for angle in (-20, 0, 20):
            mj.mj_resetData(model, d)
            for side in "rl":
                d.joint("mtp_angle_" + side).qpos[0] = np.deg2rad(angle)
            B = project(model, d)
            P = np.column_stack([np.eye(model.nv)[:, :6], B])
            H = matrix(model, d, P)
            for side in "rl":
                for key in ("foot_col1", "foot_col3", "bofoot_col1", "bofoot_col2"):
                    J, p = pad(model, d, side + "_" + key)
                    G = response(H, J @ P)
                    yield {
                        "mode": mode,
                        "side": side,
                        "toe_deg": angle,
                        "pad": key,
                        "x_m": p[0],
                        "y_m": p[1],
                        "z_m": p[2],
                        "normal_kg": 1 / G[2, 2],
                        "x_kg": 1 / G[0, 0],
                        "y_kg": 1 / G[1, 1],
                        "cross_xz_per_kg": G[0, 2],
                    }


if __name__ == "__main__":
    save(Path(sys.argv[1]), "mobility", list(audit()))
