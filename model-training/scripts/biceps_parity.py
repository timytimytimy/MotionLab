"""Directional parity on open triangles is a sensitivity test, not a solid classification."""

import sys
from pathlib import Path

import numpy as np
from arm_domain import Pair, series
from biceps_branch import sample
from native_report import save
from rib_surface import Surface


def inspect(folder):
    p = Pair(folder, False)
    m, d = p.m, p.d
    mesh = Surface(m, "humerus_r", "humerus_r")
    h = m.body("humerus_r").id
    dirs = np.random.default_rng(3201).normal(size=(9, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    for i, path in enumerate(series(p, 16)):
        rows = []
        for q in path:
            sample(p, q)
            R = d.xmat[h].reshape(3, 3)
            x, y = [d.site(f"BIClong_BIClong-P{k}").xpos for k in (2, 3)]

            def parity(pt):
                return sum(len(mesh.cut(d, pt, pt + R @ u)) % 2 for u in dirs)

            hits = mesh.cut(d, x, y)
            rows.append(
                [parity(x), parity(y), len(hits), hits[0][0] * 1000 if hits else np.inf]
            )
        x, y, hits, dist = np.array(rows).T
        yield dict(
            line=i,
            P2_all_odd=sum(x == 9),
            P2_mixed=sum((x > 0) & (x < 9)),
            P3_all_odd=sum(y == 9),
            P3_mixed=sum((y > 0) & (y < 9)),
            double=sum(hits == 2),
            single=sum(hits == 1),
            multiple=sum(hits > 2),
            min_first_mm=min(dist) if np.isfinite(dist).any() else None,
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "parity", list(inspect(Path(sys.argv[1]))))
