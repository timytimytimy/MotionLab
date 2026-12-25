"""Static initialization and transmission audit on the exact WM pilot start."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np
from body_session import Session
from dn_case import Case
from fiber_fixedpoint import stationary
from native_report import save


def balance(c, lib, L, x, act):
    law = ct.CDLL(lib).law_at_rest
    law.argtypes = [ct.c_void_p, ct.c_int, ct.c_double, ct.c_double, ct.c_void_p]
    law.restype = None
    t = c.t
    sn = np.minimum(t["pen_h"] / x, t["mc_sinmax"][t["mset"]])
    cosine = np.sqrt(1 - sn**2)
    a = np.empty((416, 3))
    for j in range(416):
        law(c.ft, j, x[j], L[j], a[j].ctypes.data)
    pe, se, fl = a.T
    return (se - (pe + act * fl) * cosine) * t["fmax"]


def run(folder, lib, out):
    c = Case(folder, lib)
    s = Session(folder, lib, 1, 32, squat=True)
    start = s.reset()
    _, d, prev = s.live.boundary
    m = d.model
    ids = np.array([m.actuator(n).id for n in c.names])
    L = d.actuator_length[ids].copy()
    act = start["activation"][:416]
    ref = c.t["lopt"]
    for _ in range(250):
        ref, F, _ = c.step(L, ref, act, 0.001)
    np.testing.assert_array_equal(prev, ref)
    x, f = stationary(c, L, act)
    y, _, err = c.step(L, x, act, 0.00025)
    old = balance(c, lib, L, ref, act)
    new = balance(c, lib, L, x, act)
    rows = []
    for j, n in enumerate(c.names):
        rows.append(
            {
                "name": n,
                "rigid": int(c.t["rigid"][j]),
                "old_gap_N": "" if c.t["rigid"][j] else old[j],
                "new_gap_N": "" if c.t["rigid"][j] else new[j],
                "act": act[j],
                "legacy_mm": 1000 * ref[j],
                "static_mm": 1000 * x[j],
                "diff_mm": 1000 * (x[j] - ref[j]),
                "old_N": F[j],
                "new_N": f[j],
                "new_drift_mm": 1000 * (y[j] - x[j]),
                "residual": err[j],
                "bound": int(x[j] <= c.t["lce_min"][j] + 1e-12),
            }
        )
    save(out, "init", rows)
    s.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
