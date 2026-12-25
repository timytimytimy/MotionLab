"""Paired six-axis stress; this set has no measured tissue labels."""

import sys
from pathlib import Path

import numpy as np
from il_boundary import Probe, outside
from native_report import save


def compare(folder, count=2048):
    old, new = [Probe(folder, k) for k in (False, True)]
    other = np.setdiff1d(np.arange(old.m.nu), old.ids)
    samples = []
    for q in np.random.default_rng(1287).uniform(old.lo, old.hi, (count, 6)):
        a, b = [p.sample(q) for p in (old, new)]
        np.testing.assert_array_equal(
            old.d.actuator_length[other], new.d.actuator_length[other]
        )
        if not np.array_equal(a[5], b[5]):
            raise ValueError("geometry")
        ideal = np.array([outside(x, r) for x, r in zip(b[5], new.radius)])
        samples.append([a[1], b[1], ideal, b[3], b[4], a[0], b[0]])
    for i, name in enumerate(old.names):
        x, y, z, g, h, n, m = np.array(samples)[:, :, i].T
        ok = np.isfinite(z) & (h >= 0)
        yield dict(
            name=name,
            N=count,
            inside=int(sum(g < 0)),
            end_cap=int(sum(h < 0)),
            outside=int(ok.sum()),
            old_mm=max(abs(x[ok] - z[ok])) * 1000,
            new_mm=max(abs(y[ok] - z[ok])) * 1000,
            changed=int(sum(x != y)),
            old_wrap=int(sum(n > 2)),
            new_wrap=int(sum(m > 2)),
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "holdout", list(compare(Path(sys.argv[1]))))
