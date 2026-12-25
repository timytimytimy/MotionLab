"""Can the source return different lengths at the same anatomical pose?"""

import sys
from pathlib import Path
import numpy as np
import opensim as osim
from arm_domain import Pair, series
from native_report import save


def run(folder):
    p = Pair(folder, True)
    path = list(series(p, 2))[1]
    for mode, indices in [
        ("forward", range(15)),
        ("reverse", range(14, -1, -1)),
        ("cold", range(5, 10)),
        ("local", np.linspace(6, 8, 101)),
        ("back", np.linspace(8, 6, 101)),
    ]:
        for i, k in enumerate(indices):
            if i == 0 or mode == "cold":
                p = Pair(folder, True)
                p.muscles = [p.o.getMuscles().get(n) for n in ("BIClong", "BICshort")]
            q = path[int(k)] + (k - int(k)) * (path[int(k) + 1] - path[int(k)])
            L = p.source(q)
            out = dict(mode=mode, frame=k, long_mm=L[0] * 1000, short_mm=L[1] * 1000)
            for name, a in zip(["long", "short"], p.muscles):
                gp = a.getGeometryPath()
                current = gp.getCurrentPath(p.s)
                out[name + "_points"] = current.getSize()
                out[name + "_path"] = "|".join(
                    current.get(i).getName()
                    for i in range(current.getSize())
                    if current.get(i).getConcreteClassName() == "PathWrapPoint"
                )
                wraps = [
                    osim.PathWrapPoint.safeDownCast(current.get(j))
                    for j in range(current.getSize())
                    if current.get(j).getConcreteClassName() == "PathWrapPoint"
                ]
                out[name + "_arc_mm"] = 1000 * sum(w.getWrapLength(p.s) for w in wraps)
                out[name + "_owner"] = "|".join(
                    w.getParentFrame().getName() for w in wraps
                )
                out[name + "_chord_mm"] = (
                    1000
                    * np.linalg.norm(
                        wraps[0].getLocation(p.s).to_numpy()
                        - wraps[1].getLocation(p.s).to_numpy()
                    )
                    if len(wraps) == 2
                    else None
                )
            yield out
    a, b = 7.08, 7.10
    for _ in range(24):
        k = (a + b) / 2
        q = path[7] + (k - 7) * (path[8] - path[7])
        if p.source(q)[0] > 0.44:
            a = k
        else:
            b = k
    for k in (a, b):
        q = path[7] + (k - 7) * (path[8] - path[7])
        L = p.source(q)
        current = p.muscles[0].getGeometryPath().getCurrentPath(p.s)
        pts = [osim.PathWrapPoint.safeDownCast(current.get(j)) for j in (2, 3)]
        if not all(pts):
            raise ValueError("unexpected path")
        yield dict(
            mode="boundary",
            frame=format(k, ".14g"),
            long_mm=L[0] * 1000,
            short_mm=L[1] * 1000,
            long_points=current.getSize(),
            long_arc_mm=sum(w.getWrapLength(p.s) for w in pts) * 1000,
            long_owner="|".join(w.getParentFrame().getName() for w in pts),
            long_chord_mm=1000
            * np.linalg.norm(
                pts[0].getLocation(p.s).to_numpy() - pts[1].getLocation(p.s).to_numpy()
            ),
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "history", list(run(Path(sys.argv[1]))))
