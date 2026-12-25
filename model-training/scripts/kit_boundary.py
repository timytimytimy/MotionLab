"""Aggregate range and source arc diagnostics on the same private development set."""

import sys, os
from pathlib import Path
import numpy as np
import opensim as osim
from kit_routes import inputs, Pair, save


def run(folder, files):
    p = Pair(folder, False)
    p.muscles = [p.o.getMuscles().get("BIClong")]
    lo, hi = np.array(p.bounds).T

    def measure(q):
        L = p.source(q)[0]
        cur = p.muscles[0].getGeometryPath().getCurrentPath(p.s)
        pts = [
            osim.PathWrapPoint.safeDownCast(cur.get(j))
            for j in range(cur.getSize())
            if cur.get(j).getConcreteClassName() == "PathWrapPoint"
        ]
        return 1000 * np.array(
            [
                L,
                sum(
                    w.getWrapLength(p.s)
                    for w in pts
                    if w.getParentFrame().getName() == "humerus"
                ),
            ]
        )

    for side in "rl":
        allq = []
        cases = []
        for m, Q in inputs(files):
            path = Q[:, [m.joint(k + "_" + side).qposadr[0] for k in p.keys]]
            allq.append(path)
            vals = np.array([measure(q) for q in path])
            diff = np.abs(np.diff(vals[:, 0]))
            for i in np.flatnonzero(diff > 1):
                a, b = path[i : i + 2]
                x, y = vals[i : i + 2]
                for _ in range(20):
                    c = (a + b) / 2
                    z = measure(c)
                    if abs(x[0] - z[0]) > abs(z[0] - y[0]):
                        b, y = c, z
                    else:
                        a, x = c, z
                if abs(x[0] - y[0]) > 1:
                    cases.append((np.maximum(lo - a, a - hi), abs(x - y)))
        Q = np.vstack(allq)
        for k, name in enumerate(p.keys):
            col = Q[:, k]
            yield dict(
                side=side,
                axis=name,
                frames=len(col),
                below=int(sum(col < lo[k])),
                above=int(sum(col > hi[k])),
                outside_gt_1e_minus6=int(
                    sum((col < lo[k] - 1e-6) | (col > hi[k] + 1e-6))
                ),
                jump_count=len(cases),
                jump_outside=sum(g[k] > 0 for g, d in cases),
                jump_all_in_range=sum(max(g) <= 0 for g, d in cases),
                max_jump_mm=max([d[0] for g, d in cases], default=0),
                max_arc_change_mm=max([d[1] for g, d in cases], default=0),
            )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(Path(sys.argv[2]), "boundary", list(run(Path(sys.argv[1]), files)))
