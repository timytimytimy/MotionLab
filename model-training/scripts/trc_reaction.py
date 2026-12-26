"""Recover equality loads implied by a static reduced solution, without applying them."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_contact import tangent
from native_report import save
from scipy.optimize import linprog
from trc_rig import FRAMES, Audit, Rig, arms
from trc_static import allocate


def check(r, root):
    m, d = r.m, r.d
    eye = np.eye(m.nv)
    for i, f in enumerate(FRAMES, 1):
        r.read(f)
        with np.load(root / f"dev01_{i}.npz") as raw:
            if raw["allow_training"] or raw["frames"].tolist() != [f]:
                raise ValueError("frame")
            q = raw["qpos"][0]
            forces = raw["forces"]
        r.forward(q)
        r.endpoint()
        audit = Audit()
        audit.support(d, eye, None, None, None, None)
        G = audit.inside
        v, x = allocate(r.P.T @ G, r.M, r.target)
        F = r.low + (r.high - r.low) * x
        C = np.column_stack(
            [
                arms(m, d, eye)[r.ids].T,
                r.extra.matrix(m, d).T,
                eye[r.dofs].T @ r.R,
                r.thumb.matrix(m, d).T,
            ]
        )
        np.testing.assert_allclose(r.P.T @ C, r.C, atol=1e-8, rtol=0)
        gap = d.qfrc_bias - d.qfrc_passive - G @ v - C @ F
        tangent(r.ex, d)
        mj.mj_step1(m, d)
        idx = np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY)
        J = np.empty((len(idx), m.nv))
        for k, j in enumerate(idx):
            y = np.zeros(d.nefc)
            y[j] = 1
            mj.mj_mulJacTVec(m, d, J[k], y)
        reaction, _, rank, _ = np.linalg.lstsq(J.T, gap, rcond=None)
        err = max(abs(gap - J.T @ reaction))
        names = [m.joint(m.eq_obj1id[d.efc_id[j]]).name for j in idx]
        if rank != len(idx) or err > 1e-6:
            raise ValueError(
                (rank, len(idx), err, max(abs(r.P.T @ gap)), abs(J @ r.P).max())
            )
        # Outer square of friction cone; allow all equality reactions.
        Q = audit.Q
        N = Q.shape[1]
        A = np.column_stack([Q, C * (r.high - r.low), J.T, np.zeros(m.nv)])
        rhs = d.qfrc_bias - d.qfrc_passive - C @ r.low
        obj = np.zeros(A.shape[1])
        obj[-1] = 1.0
        B = np.zeros((4, len(obj)))
        for j, side in enumerate("rl"):
            k = names.index("knee_angle_translation2_" + side)
            B[2 * j : 2 * j + 2, N + len(F) + k] = [1, -1]
        B[:, -1] = -1
        sol = linprog(
            obj,
            A_ub=B,
            b_ub=np.zeros(4),
            A_eq=A,
            b_eq=rhs,
            bounds=[(0, None)] * N
            + [(0, 1)] * len(F)
            + [(None, None)] * len(idx)
            + [(0, None)],
            method="highs",
        )
        if (
            not sol.success
            or max(abs(A @ sol.x - rhs)) > 1e-6
            or max(B @ sol.x) > 1e-6
            or max(abs(F - forces)) > 1e-6
        ):
            raise ValueError("reaction audit")
        y, z = sol.eqlin.marginals, sol.ineqlin.marginals
        cost = obj - A.T @ y - B.T @ z
        dual = rhs @ y + np.minimum(cost[N : N + len(F)], 0).sum()
        if (
            max(z) > 1e-8
            or min(cost[:N]) < -1e-8
            or max(abs(cost[N + len(F) : -1])) > 1e-8
            or cost[-1] < -1e-8
            or abs(dual - sol.fun) > 1e-5
        ):
            raise ValueError("dual")
        d.qacc[:] = 0
        mj.mj_inverse(m, d)
        for side in "rl":
            name = "knee_angle_translation2_" + side
            k = names.index(name)
            yield {
                "frame": f,
                "axis": name,
                "needed_N": reaction[k],
                "bilateral_min_peak_lower_N": dual,
                "inverse_zero_N": d.efc_force[idx[k]],
                "full_error": err,
                "null_error": abs(J @ r.P).max(),
                "allocation_change_N": max(abs(F - forces)),
            }


if __name__ == "__main__":
    folder, lib, source, root, dest = map(Path, sys.argv[1:])
    save(dest, "reaction", list(check(Rig(folder, lib, source, thumb=True), root)))
