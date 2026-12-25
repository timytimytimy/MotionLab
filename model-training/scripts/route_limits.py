"""Resolve branch switches separately from cylinder entry. Extra off-grid shoulder test."""

import json
import sys
from pathlib import Path

import numpy as np
from mechanics import arms, build, independent, project, setup
from moving_routes import Routes


def rectus(m, side="r"):
    d, _ = setup(m, 1)
    n = "rect_abd_" + side
    i = m.actuator(n).id
    t = m.actuator_trnid[i, 0]

    def measure(q):
        d.joint("flex_extension").qpos[0] = q
        project(m, d)
        g = d.geom("Cylinder_abdomen")
        a, b = [d.site(f"{n}_{n}-P{j}").xpos for j in (1, 2)]
        radius = np.linalg.norm(((a - g.xpos) @ g.xmat.reshape(3, 3))[:2])
        limits = [
            m.joint(j).name
            for j in range(m.njnt)
            if m.jnt_limited[j]
            and not m.jnt_range[j, 0] - 1e-8
            <= d.qpos[m.jnt_qposadr[j]]
            <= m.jnt_range[j, 1] + 1e-8
        ]
        return dict(
            q=q,
            side=side,
            nodes=int(d.ten_wrapnum[t]),
            length=d.actuator_length[i],
            direct=np.linalg.norm(a - b),
            clearance=radius - m.geom("Cylinder_abdomen").size[0],
            outside=limits,
        )

    for lo, hi in [(-0.721, -0.72075), (-0.71925, -0.719), (-0.7185, -0.71825)]:
        a, b = measure(lo), measure(hi)
        for _ in range(19):
            v = measure((a["q"] + b["q"]) / 2)
            if abs(a["length"] - v["length"]) < abs(b["length"] - v["length"]):
                a = v
            else:
                b = v
        yield [a, b]


def sweep(m, r):
    d, _ = setup(m, 0)
    i = m.actuator("DELT2").id
    k = list(independent(m)).index(m.joint("shoulder_elv_r").id)
    o, s = r.o, r.state
    a = o.getMuscles().get("DELT2")
    c = o.getCoordinateSet().get("shoulder_elv")
    for deg in range(10, 111):
        q = np.deg2rad(deg)
        if not c.getRangeMin() <= q <= c.getRangeMax():
            raise ValueError(q)
        d.joint("shoulder_elv_r").qpos[0] = q
        B = project(m, d)
        length, G, pts = r.geometry(m, d, i)
        c.setValue(s, q, False)
        o.assemble(s)
        o.realizePosition(s)
        if abs(c.getValue(s) - q) > 1e-7:
            raise ValueError("assembly")
        yield (
            d,
            pts,
            dict(
                deg=deg,
                native=arms(m, d, B)[i, k],
                moving=-G @ B[:, k],
                source=a.computeMomentArm(s, c),
                L=[d.actuator_length[i], length, a.getLength(s)],
            ),
        )


if __name__ == "__main__":
    m = build(False)
    r = Routes(m, Path(sys.argv[1]) / "mob7.osim")
    print(
        json.dumps(
            dict(
                rectus=[v for side in "rl" for v in rectus(m, side)],
                shoulder=[x for _, _, x in sweep(m, r)],
            ),
            allow_nan=False,
        )
    )
