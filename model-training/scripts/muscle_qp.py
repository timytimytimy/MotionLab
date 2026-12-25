"""Bounded moment allocation. The equality defines a residual variable, never a body constraint."""

import clarabel as cl
import numpy as np
import scipy.sparse as sp


def allocate(A, b, base):
    n = len(base)
    k = len(b)
    identity = sp.eye(n, format="csc")
    Q = sp.diags(np.r_[np.full(n, 0.01), np.ones(k)], format="csc")
    G = sp.bmat([[A, -sp.eye(k)], [identity, None], [-identity, None]], format="csc")
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    sol = cl.DefaultSolver(
        Q,
        np.r_[-0.01 * base, np.zeros(k)],
        G,
        np.r_[b, np.ones(n), np.zeros(n)],
        [cl.ZeroConeT(k), cl.NonnegativeConeT(2 * n)],
        cfg,
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise ValueError(sol.status)
    return np.clip(sol.x[:n], 0, 1)
