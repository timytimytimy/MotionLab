"""Shared constrained search step for offline trajectory generation."""

import clarabel as cl
import numpy as np
import scipy.sparse as sp


def solve_soft_qp(h, linear, violation, grad, radius, *, walls=None):
    """Minimize a quadratic with squared penalties on positive violations."""
    n = len(linear)
    keep = (violation + np.linalg.norm(grad, axis=1) * radius * 2.5) > 0
    grad, violation = grad[keep], violation[keep]
    count = len(violation)
    if not count and walls is None:
        return np.linalg.solve(h, -linear)
    opts = cl.DefaultSettings()
    opts.verbose = False
    identity = sp.eye(count)
    subject = sp.hstack([sp.csc_matrix(grad), -identity], format="csc")
    if walls is not None:
        # Inequalities in the local parameter model only. A trial still runs
        # through the unchanged forward simulator and the original validator.
        intercept, jac = walls
        live = (intercept + np.linalg.norm(jac, axis=1) * radius * 2.5) > 0
        bound = sp.hstack(
            [sp.csc_matrix(jac[live]), sp.csc_matrix((int(live.sum()), count))]
        )
        subject = sp.vstack([subject, bound], format="csc")
        violation = np.r_[violation, intercept[live]]
        if not len(violation):
            return np.linalg.solve(h, -linear)
    problem = cl.DefaultSolver(
        sp.block_diag((sp.csc_matrix(h), identity), format="csc"),
        np.r_[linear, np.zeros(count)],
        subject,
        -violation,
        [cl.NonnegativeConeT(len(violation))],
        opts,
    )
    sol = problem.solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(str(sol.status))
    return np.array(sol.x[:n])
