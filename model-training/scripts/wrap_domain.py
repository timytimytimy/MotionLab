"""Refine each channel's largest step separately, plus true open-loop samples."""

import sys
from pathlib import Path
import numpy as np
from arm_domain import Pair, series
from blade_release import run
from native_report import save
from radius_routes import RadiusRoutes


def stats(mode, line, L):
    for i, name in enumerate(("host", "donor")):
        j = np.argmax(abs(np.diff(L[:, i])))
        yield dict(
            mode=mode,
            line=line,
            channel=name,
            cell=j,
            max_step_mm=abs(L[j + 1, i] - L[j, i]),
            max_gap_mm=max(abs(L[:, 0] - L[:, 1])),
            refined_mm=None,
            span_rad=None,
        )


def stress(folder):
    for free in (False, True):
        p = Pair(folder, free)
        r = RadiusRoutes(p.m, folder / "mob7.osim")
        p.muscles = [p.o.getMuscles().get("BIClong")]

        def sample(q):
            p.ex.forward(
                p.d,
                {
                    k + "_" + side: v
                    for side in "rl"
                    for k, v in zip(p.keys, q, strict=True)
                },
            )
            r.apply(p.m, p.d)
            return np.array([p.d.actuator("BIClong").length[0], p.source(q)[0]]) * 1000

        for line, path in enumerate(series(p, 16)):
            L = np.array([sample(q) for q in path])
            for i, row in enumerate(
                stats("independent" if free else "linked", line, L)
            ):
                j = row["cell"]
                a, b = path[j : j + 2]
                x, y = L[j : j + 2, i]
                for _ in range(22):
                    c = (a + b) / 2
                    z = sample(c)[i]
                    if abs(x - z) > abs(z - y):
                        b, y = c, z
                    else:
                        a, x = c, z
                row.update(refined_mm=abs(x - y), span_rad=max(abs(a - b)))
                yield row


def release(folder, lib, source, data, deg):
    p = Pair(folder, True)
    p.muscles = [p.o.getMuscles().get("BIClong")]
    values = []

    def record(ex, d, t):
        q = np.array([d.joint(k + "_r").qpos[0] for k in p.keys])
        values.append([d.actuator("BIClong").length[0], p.source(q)[0]])

    list(run(folder, lib, source, data, deg, 0.25, radius=True, observe=record))
    if len(values) != 400:
        raise ValueError("incomplete")
    yield from stats("release", deg, np.array(values) * 1000)


if __name__ == "__main__":
    folder, lib, source, data, out, case = sys.argv[1:]
    rows = (
        stress(Path(folder))
        if case == "stress"
        else release(Path(folder), lib, Path(source), Path(data), int(case))
    )
    save(Path(out), "domain_" + case, list(rows))
