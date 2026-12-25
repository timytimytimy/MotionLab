"""Numerically check the displacement envelope with full FK and actual mesh vertices."""

import sys
from pathlib import Path
import numpy as np
from arm_domain import Pair
from free_blade import KEYS, host, save, mesh
from blade_sweep import motion_bound


def check(folder):
    p = Pair(folder, True)
    m, d = p.m, p.d
    rng = np.random.default_rng(96)
    for side in "rl":
        keys = [k[:-1] + side for k in KEYS]
        name = "scapula_" + side
        p.ex.forward(d, {})
        x0, _ = host(d, name)
        _, tri = mesh(m, d, name)
        bound = motion_bound(m, side, keys, tri, x0)
        g = m.geom(name)
        k = g.dataid[0]
        start = m.mesh_vertadr[k]
        local = m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)

        def vertices(q):
            p.ex.forward(d, dict(zip(keys, q, strict=True)))
            return local @ d.geom_xmat[g.id].reshape(3, 3).T + d.geom_xpos[g.id]

        limits = np.array([p.bounds[p.keys.index(k[:-2])] for k in keys])
        for group in [-1, 0, 1, 2, 3, 4, 6]:
            ratios = []
            for _ in range(10):
                a, b = rng.uniform(*limits.T, (2, 8))
                if group >= 0:
                    b[np.arange(8) != group] = a[np.arange(8) != group]
                cap = bound(a, b)
                mid = vertices((a + b) / 2)
                for t in (0.0, 0.25, 0.75, 1.0):
                    movement = np.linalg.norm(
                        vertices(a + t * (b - a)) - mid, axis=1
                    ).max()
                    if movement > cap * abs(t - 0.5) + 1e-10:
                        raise ValueError("envelope")
                    ratios.append(movement / (cap * abs(t - 0.5)))
            yield dict(
                side=side,
                group=keys[group] if group >= 0 else "combined",
                vertices=len(local),
                checks=len(ratios),
                max_ratio=max(ratios),
            )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "envelope", list(check(Path(sys.argv[1]))))
