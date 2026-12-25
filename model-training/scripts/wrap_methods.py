"""Probe all documented OpenSim ellipsoid path methods on the same poses."""

import sys, re, tempfile
from pathlib import Path
import numpy as np
import opensim as osim
from arm_domain import Pair, series
from native_report import save


def run(folder):
    p = Pair(folder, True)
    paths = list(series(p, 16))
    text = (folder / "mob7.osim").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        fn = Path(tmp) / "arm.osim"
        for method in ("hybrid", "axial", "midpoint"):
            patch, n = re.subn(
                r"(<wrap_object>BIClong</wrap_object>\s*<method>)hybrid(</method>)",
                lambda m: m[1] + method + m[2],
                text,
            )
            if n != 1:
                raise ValueError(n)
            fn.write_text(patch)
            p.o = osim.Model(str(fn))
            p.s = p.o.initSystem()
            for x in p.o.getCoordinateSet():
                if not x.getLocked(p.s):
                    x.setValue(p.s, 0.0, False)
            p.coords = [
                p.o.getCoordinateSet().get("elbow_flexion" if k == "elbow_flex" else k)
                for k in p.keys
            ]
            p.muscles = [p.o.getMuscles().get("BIClong")]

            def length(q):
                return 1000 * p.source(q)[0]

            for i, path in enumerate(paths):
                L = np.array([length(q) for q in path])
                rev = np.array([length(q) for q in path[::-1]])[::-1]
                j = abs(np.diff(L)).argmax()
                a, b = path[j : j + 2]
                x, y = L[j : j + 2]
                for _ in range(22):
                    c = (a + b) / 2
                    z = length(c)
                    if abs(x - z) > abs(z - y):
                        b, y = c, z
                    else:
                        a, x = c, z
                yield dict(
                    method=method,
                    line=i,
                    cell=j,
                    max_step_mm=abs(L[j + 1] - L[j]),
                    reverse_mm=max(abs(rev - L)),
                    after22_mm=abs(x - y),
                    angle_span=max(abs(a - b)),
                    sample7=L[7],
                    original_boundary_mm=abs(
                        length(
                            paths[1][7] + 0.0848749506474 * (paths[1][8] - paths[1][7])
                        )
                        - length(
                            paths[1][7] + 0.0848749518394 * (paths[1][8] - paths[1][7])
                        )
                    ),
                )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "methods", list(run(Path(sys.argv[1]))))
