"""Bisect actual changes of tendon topology, retaining one-sided length and leverage."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_source import model
from mechanics import arms, independent, project
from path_inventory import topology


def switches(folder):
    m = model(folder)
    for n, key, lo, hi in [
        ("IL_L2", "T12_L1_FE", -0.25, 0.25),
        ("rect_abd", "flex_extension", -0.12, 0.05),
    ]:
        for s in "rl":
            d = mj.MjData(m)
            name = n + "_" + s
            i = m.actuator(name).id
            j = m.joint(key)
            col = list(independent(m)).index(j.id)
            t = m.actuator_trnid[i, 0]
            pts, wrap = topology(m, i)
            g = m.geom(wrap[0][1])

            def value(x):
                d.joint(key).qpos[0] = x
                B = project(m, d)
                dist = [
                    np.linalg.norm(
                        (
                            d.geom_xmat[g.id].reshape(3, 3).T
                            @ (d.site(p[0]).xpos - d.geom_xpos[g.id])
                        )[:2]
                    )
                    - g.size[0]
                    for p in pts
                ]
                return (
                    int(d.ten_wrapnum[t]),
                    1000 * d.actuator_length[i],
                    1000 * arms(m, d, B)[i, col],
                    1000 * min(dist),
                )

            grid = np.linspace(lo, hi, 101)
            for a, b in zip(grid, grid[1:]):
                old = value(a)[0]
                if old == value(b)[0]:
                    continue
                for _ in range(32):
                    mid = (a + b) * 0.5
                    if value(mid)[0] == old:
                        a = mid
                    else:
                        b = mid
                for width in [1e-4, 1e-6, 1e-8]:
                    left = value(a - width)
                    right = value(b + width)
                    yield dict(
                        name=name,
                        axis=key,
                        x=a,
                        width=width,
                        count=[left[0], right[0]],
                        length_step_mm=right[1] - left[1],
                        arm_step_mm=right[2] - left[2],
                        gap_mm=left[3],
                    )


if __name__ == "__main__":
    for r in switches(Path(sys.argv[1])):
        print(json.dumps(r))
