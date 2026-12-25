"""Domain image of documented donor motion. Preserve every limit flag and equality."""

import numpy as np


def mapped(factors, dependent, domains):
    if set(factors) != set(domains) or set(factors) & set(dependent):
        raise ValueError("master domain")
    out = {}
    for name in [*factors, *dependent]:
        master, slope = dependent.get(name, (name, factors.get(name)))
        if master not in factors or not np.isfinite(slope) or slope == 0:
            raise ValueError(name)
        lo, hi = domains[master]
        if not np.isfinite([lo, hi]).all() or not lo < hi:
            raise ValueError("interval")
        out[name] = np.sort(np.array([lo, hi]) * slope)
    return out


def install_image(m, folder):
    from lumbar_limits import domain

    f, dep, bounds = domain(folder)
    ranges = mapped(f, dep, bounds)
    for n in ranges:
        j = m.joint(n)
        if not j.limited[0] or m.qpos0[j.qposadr[0]] != 0:
            raise ValueError(n)
        if n in dep:
            master, slope = dep[n]
            (idx,) = np.flatnonzero(m.eq_obj1id == j.id)
            if m.eq_obj2id[idx] != m.joint(master).id or not m.eq_active0[idx]:
                raise ValueError("parent")
            np.testing.assert_allclose(
                m.eq_data[idx, :5], [0, slope / f[master], 0, 0, 0], atol=1e-12, rtol=0
            )
    for n, limits in ranges.items():
        m.joint(n).range[:] = limits
    return ranges
