"""One side at a time, same endpoints and generalized coordinates."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from il_boundary import allow_both_sides
from joint_audit import limits, random_pose
from joint_source import model
from mechanics import independent, project
from native_report import save
from wrap_screen import inventory


def isolate(folder, table):
    m = model(folder)
    allow_both_sides(m, folder)
    ids, js, indices, geom, a, b = inventory(m)
    d = mj.MjData(m)
    rng = np.random.default_rng(2601)
    dom, _ = limits(m, folder)
    col = m.jnt_qposadr[independent(m)]

    def pose():
        random_pose(m, d, dom, rng)
        return d.qpos[col].copy()

    pairs = [(pose(), pose()) for _ in range(24)]
    for row in table:
        if abs(float(row["mm21"] or 0)) <= 0.001:
            continue
        i = m.actuator(row["name"]).id
        x, y = pairs[int(row["line"])]
        t = float(row["fraction"])
        h = 2**-26

        def endpoints(k):
            ans = []
            for f in (t - h, t + h):
                d.qpos[col] = x + f * (y - x)
                project(m, d)
                X = (d.site_xpos[[a[k], b[k]]] - d.geom_xpos[geom[k]]) @ d.geom_xmat[
                    geom[k]
                ].reshape(3, 3)
                if m.geom_type[geom[k]] == mj.mjtGeom.mjGEOM_CYLINDER:
                    X[:, 2] = 0
                ans.append(
                    [
                        d.actuator_length[i],
                        np.linalg.norm(X, axis=1).min() - m.geom_size[geom[k], 0],
                    ]
                )
            return np.array(ans) * 1000

        for k in np.flatnonzero(ids == i):
            w = indices[k]
            saved = m.wrap_prm[w]
            values = endpoints(k)
            jump = values[1, 0] - values[0, 0]
            if abs(jump - float(row["delta_mm"])) > 0.0001:
                raise ValueError((row, jump))
            try:
                m.wrap_prm[w] = -1
                no = endpoints(k)
            finally:
                m.wrap_prm[w] = saved
            yield dict(
                name=row["name"],
                segment=js[k],
                geom=m.geom(geom[k]).name,
                has_side=int(saved >= 0),
                before_mm=values[0, 1],
                after_mm=values[1, 1],
                jump_mm=jump,
                free_mm=no[1, 0] - no[0, 0],
                count_same=int(row["before"] == row["after"]),
            )


if __name__ == "__main__":
    dst = Path(sys.argv[2])
    with (dst / "candidate.csv").open() as f:
        save(dst, "isolate", list(isolate(Path(sys.argv[1]), csv.DictReader(f))))
