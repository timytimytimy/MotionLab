"""Recompute nearest facet pairs at each finite-difference pose."""

import sys
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
from rib_blade import mesh
from surface_distance import nearest
from upper_contact import AC, SC, Exact, build, save


def audit(folder):
    ex, link = build(folder), Exact(folder)
    m = ex.m
    d, ref = mj.MjData(m), mj.MjData(link.m)
    for deg in (0, 15, 45, 90):
        q = {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
        link.forward(ref, q)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                q[n] = ref.joint(n).qpos[0]
        for side in "rl":
            B = ex.forward(d, q)
            rib, X = mesh(m, d, "torso_geom_13")
            name = "scapula_" + side
            _, Y = mesh(m, d, name)
            distance, x, y = nearest(X, Y)
            n = (y - x) / distance
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, y, m.body(name).id)
            exact = n @ J @ B
            for key in SC + AC:
                k = key + "_" + side
                derivatives = []
                for h in (1e-5, 5e-6):
                    values = []
                    for delta in (-h, h):
                        ex.forward(d, q | {k: q[k] + delta})
                        blade, _ = mesh(m, d, name)
                        values.append(
                            fcl.distance(
                                rib, blade, fcl.DistanceRequest(), fcl.DistanceResult()
                            )
                        )
                    derivatives.append((values[1] - values[0]) / (2 * h))
                jac = exact[ex.names.index(k)]
                yield {
                    "deg": deg,
                    "axis": k,
                    "analytic": jac,
                    "fd": derivatives[0],
                    "half": derivatives[1],
                    "error": max(abs(np.array(derivatives) - jac)),
                }


if __name__ == "__main__":
    save(Path(sys.argv[2]), "virtual", list(audit(Path(sys.argv[1]))))
