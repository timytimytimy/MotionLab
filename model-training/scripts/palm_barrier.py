"""Line search in the connected nonintersecting region, no force or virtual support."""

import numpy as np
from scipy.optimize import lsq_linear


def feasible(err, clear, seed, bounds, guess):
    lo, hi = bounds.T
    z = np.clip(guess, lo, hi)
    if not clear(z):
        return None
    for _ in range(40):
        v = err(z)
        if max(abs(v)) < 1e-10:
            return z
        h = 1e-6
        J = np.array(
            [(err(z + u * h) - err(z - u * h)) / (2 * h) for u in np.eye(len(z))]
        ).T
        # First use the minimum norm increment. Reject steps into the rib mesh.
        # If blocked, also test preserving proximal coordinates locally.
        options = []
        for start in (0, 2, 5):
            fit = lsq_linear(
                J[:, start:],
                -v,
                bounds=(lo[start:] - z[start:], hi[start:] - z[start:]),
                method="bvls",
            )
            if not fit.success:
                continue
            u = np.r_[np.zeros(start), fit.x]
            for k in range(12):
                y = np.clip(z + u / 2**k, lo, hi)
                score = np.linalg.norm(err(y))
                if score < np.linalg.norm(v) and clear(y):
                    options.append((score, np.linalg.norm(y - seed), y))
                    break
            if options and options[-1][0] < np.linalg.norm(v) / 2:
                break
        if not options:
            return None
        z = min(options, key=lambda a: a[:2])[2]
    return None
