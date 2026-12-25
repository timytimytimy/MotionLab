"""Range of each source transform. Keep the master range separate from its image."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as os
from exact_joints import Exact
from numpy.polynomial import Polynomial


def extrema(f, domain):
    lo, hi = domain
    knots = [f.getX(i) for i in range(f.getSize())]
    if lo < knots[0] or hi > knots[-1]:
        raise ValueError((domain, knots))
    points = [lo] + [x for x in knots if lo < x < hi] + [hi]

    def y(x):
        return f.calcValue(os.Vector(1, x))

    def slope(x):
        return f.calcDerivative([0], os.Vector(1, x))

    candidates = points.copy()
    residual = 0.0
    for a, b in zip(points, points[1:]):
        h = b - a
        dy = y(b) - y(a)
        v, w = h * slope(a), h * slope(b)
        poly = Polynomial([y(a), v, 3 * dy - 2 * v - w, v + w - 2 * dy])
        for r in poly.deriv().roots():
            if abs(r.imag) < 1e-12 and 0 < r.real < 1:
                candidates.append(a + h * float(r.real))
        for t in (0.125, 0.375, 0.5, 0.75, 0.9375):
            residual = max(residual, abs(y(a + t * h) - poly(t)))
    if residual > 1e-11:
        raise ValueError(residual)
    x = sorted(candidates, key=y)
    return [y(x[0]), y(x[-1])], [x[0], x[-1]], residual


def envelope(ex):
    m = ex.m
    for name, (master, f) in ex.curves.items():
        domain = ex.source_ranges[master].copy()
        old = m.joint(name).range.copy()
        bounds, at, residual = extrema(f, domain)
        grid = np.linspace(*domain, 12001)
        values = np.array([f.calcValue(os.Vector(1, x)) for x in grid])

        def violation(b):
            return np.maximum(0, np.maximum(b[0] - values, values - b[1]))

        yield dict(
            name=name,
            master=master,
            domain=domain.tolist(),
            old=old.tolist(),
            image=bounds,
            at=at,
            fit_error=residual,
            old_peak=violation(old).max(),
            new_peak=violation(bounds).max(),
            old_count=int((violation(old) > 0).sum()),
        )


def install(ex):
    # Cache the input ranges before overwriting physical component ranges.
    rows = list(envelope(ex))
    for row in rows:
        ex.m.joint(row["name"]).range[:] = row["image"]
    return rows


if __name__ == "__main__":
    for r in envelope(Exact(Path(sys.argv[1]))):
        print(json.dumps(r), flush=True)
