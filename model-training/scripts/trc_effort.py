"""Minimum squared normalized force increments on the exact static equilibrium set."""

import clarabel as cl
import numpy as np
import scipy.sparse as sp


def effort(M, y, J, load):
    k, n = M.shape
    m = J.shape[1]
    A = np.vstack([np.c_[M, J[:k]], np.c_[np.zeros((6, n)), J[k:]]])
    b = np.r_[y, load]
    I = np.eye(n + m)
    constraints = np.vstack([A, -I, I[:n]])
    rhs = np.r_[b, np.zeros(n + m), np.ones(n)]
    cones = [cl.ZeroConeT(len(b)), cl.NonnegativeConeT(m + 2 * n)]
    settings = cl.DefaultSettings()
    settings.verbose = False
    out = cl.DefaultSolver(
        sp.diags(np.r_[np.ones(n), np.zeros(m)], format="csc"),
        np.zeros(n + m),
        sp.csc_matrix(constraints),
        rhs,
        cones,
        settings,
    ).solve()
    if str(out.status) != "Solved":
        raise ValueError(str(out.status))
    z = np.array(out.x)
    x = z[:n].clip(0, 1)
    f = np.maximum(z[n:], 0.0)
    check = max(abs(A @ np.r_[x, f] - b))
    if (
        not np.isfinite(z).all()
        or check > 1e-6
        or abs(out.obj_val - out.obj_val_dual) > 1e-6
    ):
        raise ValueError("QP residual")
    return x, f, check
