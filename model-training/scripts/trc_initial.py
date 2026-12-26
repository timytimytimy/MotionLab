"""Rest only. Diagnostic constrained acceleration via the unmodified native inverse operator."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_report import save
from scipy.linalg import null_space
from scipy.optimize import root
from trc_dynamic import Spine, run
from trc_rig import FRAMES, Rig


def solve(m, d, P, tau):
    M = np.empty((m.nv, m.nv))
    mj.mj_fullM(m, M, d.qM)
    V = P @ np.linalg.inv(np.linalg.cholesky(P.T @ M @ P).T)

    def fun(z):
        d.qacc[:] = V @ z
        mj.mj_inverse(m, d)
        return V.T @ (d.qfrc_inverse - tau)

    result = root(fun, np.zeros(V.shape[1]), tol=1e-10)
    fun(result.x)
    err = max(abs(P.T @ (d.qfrc_inverse - tau)))
    if not np.isfinite(err) or err > 1e-6:
        raise ValueError((result.message, err))
    return d.qacc.copy(), err


def cases(r, folder):
    m, d = r.m, r.d
    orig = m.eq_data.copy()
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    r.read(FRAMES[0])
    spine = Spine(r)
    for f in FRAMES:
        m.eq_data[:] = orig
        next(run(r, spine, folder, f, 0.5, 0.5))
        native = d.qacc.copy()
        tau = d.qfrc_applied.copy()
        with np.load(folder / f"dev01_{FRAMES.index(f) + 1}.npz") as raw:
            q = raw["qpos"][0]
            forces = raw["forces"]
        r.forward(q)
        if np.any(d.qvel):
            raise ValueError("rest only")
        np.testing.assert_allclose(r.P.T @ tau, r.C @ forces, atol=1e-6, rtol=0)
        mj.mj_step1(m, d)
        names = []
        rows = []
        for j in np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY):
            y = np.zeros(d.nefc)
            y[j] = 1
            g = np.empty(m.nv)
            mj.mj_mulJacTVec(m, d, g, y)
            names.append(m.joint(m.eq_obj1id[d.efc_id[j]]).name)
            rows.append(g)
        J = np.array(rows)
        knee = np.array([n.startswith("knee_") for n in names])
        pair = [names.index("knee_angle_translation2_" + s) for s in "rl"]
        if abs(J @ r.P).max() > 1e-8:
            raise ValueError("projection")
        fd = []
        for name in np.asarray(names)[knee]:
            parent, curve = r.ex.curves[name]
            x = float(d.joint(parent).qpos[0])
            h = 1e-5
            slope = (
                curve.calcValue(os.Vector(1, x + h))
                - curve.calcValue(os.Vector(1, x - h))
            ) / (2 * h)
            fd.append(
                abs(slope - r.P[m.joint(name).dofadr[0], 6 + r.names.index(parent)])
            )
        if len(fd) != 14 or max(fd) > 1e-7:
            raise ValueError(("knee slope", len(fd), max(fd)))
        for label, P in [
            ("native_inverse", np.eye(m.nv)),
            ("translation2", null_space(J[pair])),
            ("knees", null_space(J[knee])),
            ("all", r.P),
        ]:
            a, err = solve(m, d, P, tau)
            if label == "native_inverse":
                np.testing.assert_allclose(a, native, rtol=0, atol=1e-6)
            print(
                f,
                label,
                a[2],
                native[2],
                max(abs(a - native)),
                max(abs(J[pair] @ a)),
                flush=True,
            )
            yield {
                "frame": f,
                "mode": label,
                "eliminated": m.nv - P.shape[1],
                "vertical_mps2": a[2],
                "native_forward_mps2": native[2],
                "pair_max_mps2": max(abs(J[pair] @ a)),
                "error": err,
                "slope_error": max(fd),
                "native_difference": max(abs(a - native))
                if label == "native_inverse"
                else "",
            }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:])
    save(dest, "initial", list(cases(Rig(folder, lib, source, thumb=True), path)))
