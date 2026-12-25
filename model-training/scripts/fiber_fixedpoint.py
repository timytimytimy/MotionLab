"""Fixed point of the native implicit solve at constant length and activation."""

import numpy as np


def stationary(c, L, act):
    # Geometric maximum when no length is left for the tendon.
    t = c.t
    L = np.ascontiguousarray(L, dtype=np.float64)
    act = np.ascontiguousarray(act, dtype=np.float64)
    if (
        L.shape != (416,)
        or act.shape != (416,)
        or not np.isfinite(act).all()
        or np.any((act < 0) | (act > 1))
    ):
        raise ValueError("state")
    lo = t["lce_min"].copy()
    hi = np.maximum(lo, np.hypot(L, t["pen_h"]))
    if lo.shape != (416,) or not np.isfinite(hi).all() or np.any(L <= 0):
        raise ValueError("geometry")
    initial = t["lopt"]
    for _ in range(56):
        x = (lo + hi) * 0.5
        y, _, _ = c.step(L, x, act, 0.001)
        # If an interval is force-free, select the closest fixed point to initial.
        up = (y > x) | ((y == x) & (x < initial))
        lo = np.where(up, x, lo)
        hi = np.where(up, hi, x)
    state = (lo + hi) * 0.5
    rigid = t["rigid"].astype(bool)
    state[rigid] = c.step(L, state, act, 0.001)[0][rigid]
    y, F, _err = c.step(L, state, act, 0.001)
    if np.max(abs(y - state)) > 1e-10:
        raise ValueError(
            ("fixed point", np.max(abs(y - state)), c.names[np.argmax(abs(y - state))])
        )
    return state, F
