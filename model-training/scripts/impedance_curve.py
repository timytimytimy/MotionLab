"""Two fixed measured anchors, native MuJoCo sigmoid, no per-step updates."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from normal_material import Normal
from probe_mp import fixture, reaction, reference


def smooth(s):
    if not 0 <= s <= 1:
        raise ValueError("outside width")
    return 2 * s * s if s <= 0.5 else 1 - 2 * (1 - s) ** 2


def anchors(lo, hi, diag, damping, inertance):
    # lo and hi: displacement (m), static reaction (N).
    x1, f1 = lo
    x2, f2 = hi
    if not np.isfinite([x1, x2, f1, f2]).all() or not (0 < x1 < x2 and 0 < f1 < f2):
        raise ValueError("anchors")
    ref, imp = Normal(f2 / x2, damping, inertance).encode(diag)
    d2 = imp[1]
    g = (f1 / x1) / (f2 / x2) * d2 * d2 / (1 - d2)
    d1 = 2 / (1 + np.sqrt(1 + 4 / g))
    q = smooth(x1 / x2)
    if q == 1:
        raise ValueError("singular")
    d0 = (d1 - q * d2) / (1 - q)
    if not mj.mjMINIMP <= d0 <= d2:
        raise ValueError("not representable")
    imp[0] = d0
    imp[2] = x2
    return ref, imp


def configure(m, k, lo, hi, rate):
    tip = m.geom("tip").id
    body = m.body(f"{k}midph_r").id
    (pad,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    diag = m.body_invweight0[body, 0] + m.body_invweight0[m.geom_bodyid[tip], 0]
    ref, imp = anchors(lo, hi, diag, rate.damping, rate.inertance)
    m.geom_priority[tip] = m.geom_priority[pad] + 1
    m.geom_solimp[tip] = imp
    m.geom_solref[tip] = ref
    m.geom_margin[pad] = 0
    m.geom_margin[tip] = 0


def audit(x):
    host = fixture(False, True)
    rates = []
    for k in range(2, 6):
        reaction(host, k, 2, observe=lambda d, i: rates.append(Normal.read(d, i)))
    for geo, rot, mode in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "both"),
    ]:
        test = fixture(geo, rot)
        for k, row in enumerate(x, 2):
            configure(test, k, (row[0] / 1000, 1), (row[-1] / 1000, 6), rates[k - 2])
            old = test.geom_solimp.copy()
            f = np.array([reaction(test, k, z) for z in row])
            np.testing.assert_array_equal(old, test.geom_solimp)
            np.testing.assert_allclose(f[[0, -1]], [1.0, 6.0], rtol=0, atol=1e-6)
            if np.any(np.diff(f) <= 0):
                raise ValueError("nonmonotone")
            error = f[1:-1] - np.arange(2, 6)
            yield {
                "mode": mode,
                "digit": k,
                "endpoint_error_N": np.max(abs(f[[0, -1]] - [1.0, 6.0])),
                "middle_rmse_N": np.sqrt(np.mean(error**2)),
                "middle_max_N": abs(error).max(),
                "mean_bias_N": error.mean(),
            }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "anchor", list(audit(reference(Path(sys.argv[1])))))
