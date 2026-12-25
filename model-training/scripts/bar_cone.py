"""Static unilateral blade contact, arbitrary bilateral hand wrenches. No applied force."""

import sys
from pathlib import Path
import numpy as np
import clarabel as cl
import scipy.sparse as sp
from bar_balance import run, save


def test_cone(A, lo, hi, t, C, W, w, normals, mu):
    M = A * (hi - lo)
    M = M[:, np.linalg.norm(M, axis=0) > 1e-12]
    n = M.shape[1]
    r = len(t)
    # Variables are recruitment fractions, two [force, couple, blade force] blocks, residual.
    I = np.eye(n + 18 + r)
    U = I[:n]
    F = I[n : n + 18]
    E = I[n + 18 :]
    blocks = [M @ U + C @ F - E, W @ F, U, -U]
    rhs = [t - A @ lo, w, np.ones(n), np.zeros(n)]
    cones = [cl.ZeroConeT(r + 6), cl.NonnegativeConeT(2 * n)]
    for j, N in zip([6, 15], normals, strict=True):
        B = F[j : j + 3]
        normal = N @ B
        blocks.append(-normal[None, :])
        rhs.append(np.zeros(1))
        cones.append(cl.NonnegativeConeT(1))
        if mu is not None:
            T = np.linalg.svd(N[None, :])[2][1:]
            blocks.append(-np.vstack([mu * normal, T @ B]))
            rhs.append(np.zeros(3))
            cones.append(cl.SecondOrderConeT(3))
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    sol = cl.DefaultSolver(
        sp.csc_matrix(E.T @ E),
        np.zeros(len(I)),
        sp.csc_matrix(np.vstack(blocks)),
        np.concatenate(rhs),
        cones,
        cfg,
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise ValueError(sol.status)
    x = np.array(sol.x)
    f = F @ x
    e = M @ (U @ x) + A @ lo + C @ f - t
    forces = [f[6:9], f[15:18]]
    normal = np.array([N @ v for N, v in zip(normals, forces)])
    tangent = np.array(
        [np.linalg.norm(v - N * k) for N, v, k in zip(normals, forces, normal)]
    )
    check = max(
        np.linalg.norm(W @ f - w),
        np.linalg.norm(E @ x - e),
        max(-U @ x),
        max(U @ x - 1),
        max(-normal),
        max(tangent - mu * normal) if mu is not None else 0,
    )
    if check > 1e-5:
        raise ValueError(check)
    return dict(
        residual_Nm=np.linalg.norm(e),
        dual_gap=abs(sol.obj_val - sol.obj_val_dual),
        check=check,
        right_N=normal[0],
        left_N=normal[1],
        right_tangent_N=tangent[0],
        left_tangent_N=tangent[1],
        max_hand_force_N=max(np.linalg.norm(f[i : i + 3]) for i in (0, 9)),
        max_hand_moment_Nm=max(np.linalg.norm(f[i : i + 3]) for i in (3, 12)),
    )


def inspect(deg, level, A, lo, hi, t, C, W, g, normals):
    for kg in (0, 5, 20):
        for mu in (0.0, 0.5, 1.0, None):
            result = test_cone(
                A, lo, hi, t, C, W, np.r_[kg * g, np.zeros(3)], normals, mu
            )
            yield dict(
                deg=deg,
                level=level,
                kg=kg,
                mu="unbounded" if mu is None else mu,
                **result,
            )


if __name__ == "__main__":
    folder, lib, src, out = sys.argv[1:]
    save(Path(out), "cone", list(run(Path(folder), lib, Path(src), inspect=inspect)))
