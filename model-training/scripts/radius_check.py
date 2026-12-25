"""Paired source comparison with both elbows, wrap status and independent FD."""

import sys
from pathlib import Path
import numpy as np
from arm_domain import Pair, series
from radius_routes import RadiusRoutes, BICEPS
from mechanics import arms
from native_report import save


def run(folder, n):
    p = Pair(folder, True)
    p.muscles = [p.o.getMuscles().get(k) for k in BICEPS]
    m, d = p.m, p.d
    routes = RadiusRoutes(m, folder / "mob7.osim")
    ids = [x[0] for x in routes.moves]
    tend = [x[1] for x in routes.moves]

    def get(q):
        B = p.ex.forward(d, {k + "_" + s: v for s in "rl" for k, v in zip(p.keys, q)})
        old = d.actuator_length[ids].copy()
        idx = [
            [p.ex.names.index(k + "_" + s) for k in ("elbow_flex", "pro_sup")]
            for s in "rl"
        ]
        V = B[:, idx[0]] + B[:, idx[1]]
        d.qvel[:] = V @ np.array([0.3, -0.7])
        routes.apply(m, d)
        return (
            old,
            d.actuator_length[ids].copy(),
            -arms(m, d, V)[ids],
            d.actuator_velocity[ids].copy(),
            d.ten_wrapnum[tend].copy(),
        )

    for line, path in enumerate(series(p, n)):
        for f, q in enumerate(path):
            src = np.repeat(p.source(q), 2)
            old, L, J, v, N = get(q)
            h = 1e-6
            g = []
            for u in np.eye(len(q))[3:5]:
                a = get(q - u * h)
                b = get(q + u * h)
                if np.any(a[-1] != b[-1]):
                    raise ValueError("wrap transition in FD")
                g.append((b[1] - a[1]) / (2 * h))
            for i, k in enumerate(ids):
                yield dict(
                    line=line,
                    frame=f,
                    name=m.actuator(k).name,
                    wrap_points=N[i],
                    old_mm=1000 * (old[i] - src[i]),
                    new_mm=1000 * (L[i] - src[i]),
                    fd_mm=1000 * max(abs(J[i] - np.array(g)[:, i])),
                    speed_error=abs(v[i] - J[i] @ [0.3, -0.7]),
                )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "radius", list(run(Path(sys.argv[1]), int(sys.argv[3]))))
