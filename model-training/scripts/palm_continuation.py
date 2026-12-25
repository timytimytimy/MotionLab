"""Follow a locally feasible joint branch with box-constrained differential IK."""

import numpy as np
from scipy.optimize import lsq_linear


def follow(err, seed, bounds, previous):
    lo, hi = bounds.T
    z = np.clip(seed if previous is None else previous, lo, hi)
    # Minimum-norm linearized correction. Re-linearize at every accepted step.
    for _ in range(40):
        v = err(z)
        if max(abs(v)) < 1e-10:
            return z
        h = 1e-6
        J = np.array(
            [(err(z + u * h) - err(z - u * h)) / (2 * h) for u in np.eye(len(z))]
        ).T
        fit = lsq_linear(J, -v, bounds=(lo - z, hi - z), method="bvls")
        if not fit.success:
            return None
        for k in range(15):
            y = np.clip(z + fit.x / 2**k, lo, hi)
            if np.linalg.norm(err(y)) < np.linalg.norm(v):
                z = y
                break
        else:
            return None
    return None
