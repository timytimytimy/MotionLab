"""Sample the short arc and its tangent segments against the humeral mesh."""

import sys
from pathlib import Path

import numpy as np
from arm_domain import Pair, series
from biceps_branch import sample
from biceps_sphere import shortest
from native_report import save
from rib_surface import Surface


def partition(x, y, r, eps):
    u, v = np.linalg.norm(x), np.linalg.norm(y)
    e = x / u
    n = np.cross(x, y)
    f = np.cross(n / np.linalg.norm(n), e)
    a = np.arccos(r / u)
    b = np.arctan2(np.linalg.norm(n), x @ y) - np.arccos(r / v)
    if a >= b:
        return np.array([x, y])
    count = int(np.ceil((b - a) / (2 * np.arccos(1 - eps / r))))
    t = np.linspace(a, b, count + 1)[:, None]
    return np.vstack([x, r * (np.cos(t) * e + np.sin(t) * f), y])


def compare(folder, N=16):
    p = Pair(folder, False)
    m, d = p.m, p.d
    mesh = Surface(m, "humerus_r", "humerus_r")
    g = m.geom("BIClong_ellipsoid_BIClong").id
    r = m.geom_size[g, 0]
    h = m.body("humerus_r").id
    loc = (
        p.o.getMuscles()
        .get("BIClong")
        .getGeometryPath()
        .getPathPointSet()
        .get(2)
        .getLocation(p.s)
        .to_numpy()
    )
    for i, path in enumerate(series(p, N)):
        for j, q in enumerate(path):
            sample(p, q)
            c = d.geom_xpos[g]
            x, y = [d.site(f"BIClong_BIClong-P{k}").xpos for k in (2, 3)]
            donor = d.xpos[h] + d.xmat[h].reshape(3, 3) @ loc

            def hit(points):
                return int(next(mesh.trace(d, points), None) is not None)

            for tag, b in [("host", y), ("restore", donor)]:
                L = shortest(x - c, b - c, r)
                rows = []
                for eps in (0.0001, 0.000025):
                    pts = c + partition(x - c, b - c, r, eps)
                    assert (
                        np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() <= L + 1e-10
                    )
                    rows.append(hit(pts))
                yield dict(
                    line=i,
                    cell=j,
                    mode=tag,
                    straight=hit([x, b]),
                    arc100=rows[0],
                    arc25=rows[1],
                    components=mesh.n,
                    open_edges=int(sum(mesh.boundary)),
                )


if __name__ == "__main__":
    rows = list(compare(Path(sys.argv[1])))
    summary = []
    for tag in ("host", "restore"):
        for i in range(16):
            cells = [r for r in rows if r["line"] == i and r["mode"] == tag]
            summary.append(
                dict(
                    line=i,
                    mode=tag,
                    n=len(cells),
                    components=cells[0]["components"],
                    open_edges=cells[0]["open_edges"],
                    **{
                        k: sum(r[k] for r in cells)
                        for k in ("straight", "arc100", "arc25")
                    },
                    changed=sum(r["arc25"] != r["arc100"] for r in cells),
                )
            )
    save(Path(sys.argv[2]), "mesh", summary)
