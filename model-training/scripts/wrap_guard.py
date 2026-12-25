"""Survey wrap branches on the trunk axes and replay T12 in an independent donor."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from joint_audit import limits
from joint_source import model
from mechanics import TRUNK, arms, independent, project
from paired_mechanics import FILES, digest
from path_inventory import topology


def survey(folder):
    m = model(folder)
    d = mj.MjData(m)
    items = []
    for i in range(m.nu):
        pts, ws = topology(m, i)
        for j, g, _, shape, _, r in ws:
            for k in (j, j + 1):
                items.append(
                    (i, m.site(pts[k][0]).id, m.geom(g).id, shape == "sphere", r)
                )
    if len(items) != 524:
        raise ValueError(len(items))
    ids, site, geom, sphere, radius = map(np.asarray, zip(*items))
    tendon = m.actuator_trnid[:, 0]
    domains, _ = limits(m, folder)
    for axis in TRUNK:
        joint = m.joint(axis)
        col = list(independent(m)).index(joint.id)

        def sample(x):
            d.joint(axis).qpos[0] = x
            basis = project(m, d)
            return d.ten_wrapnum[tendon].copy(), basis

        def detail(x, i):
            counts, B = sample(x)
            uvw = np.einsum(
                "ij,ijk->ik",
                d.site_xpos[site] - d.geom_xpos[geom],
                d.geom_xmat[geom].reshape(-1, 3, 3),
            )
            uvw[~sphere, 2] = 0
            gap = np.linalg.norm(uvw, axis=1) - radius
            k = np.argmin(np.where(ids == i, gap, np.inf))
            if ids[k] != i:
                raise ValueError(i)
            return [
                counts[i],
                1000 * d.actuator_length[i],
                1000 * arms(m, d, B)[i, col],
                1000 * gap[k],
                m.site(site[k]).name,
                m.geom(geom[k]).name,
                1000 * (m.geom_size[geom[k], 1] - abs(uvw[k, 2])),
            ]

        lo, hi = np.maximum(joint.range[0], -0.25), np.minimum(joint.range[1], 0.25)
        grid = np.linspace(lo, hi, 401)
        counts = np.array([sample(x)[0] for x in grid])
        for k, i in zip(*np.where(np.diff(counts, axis=0) != 0)):
            a, b = grid[k : k + 2]
            for _ in range(34):
                x = (a + b) / 2
                if sample(x)[0][i] == counts[k, i]:
                    a = x
                else:
                    b = x
            left, r = detail(a - 1e-8, i), detail(b + 1e-8, i)
            yield dict(
                in_domain=any(low <= a <= high for low, high in domains[joint.id]),
                axis=axis,
                name=m.actuator(i).name,
                x=a,
                before=left[0],
                after=r[0],
                delta_mm=r[1] - left[1],
                arm_delta_mm=r[2] - left[2],
                left_gap_mm=left[3],
                right_gap_mm=r[3],
                site=left[4],
                geom=left[5],
                axial_margin_mm=left[6],
            )
        d.joint(axis).qpos[0] = 0


def replay(folder):
    file, sha = FILES["torso"]
    if digest(folder / file) != sha:
        raise ValueError(file)
    os.Logger.setLevelString("error")
    o = os.Model(str(folder / file))
    s = o.initSystem()
    j = o.getCoordinateSet().get("L1_T12_Flex_Ext")
    a = o.getMuscles().get("IL_L2_r")
    m = model(folder)
    d = mj.MjData(m)
    i = m.actuator("IL_L2_r").id
    col = list(independent(m)).index(m.joint("T12_L1_FE").id)

    def length(x):
        j.setValue(s, x, False)
        o.realizePosition(s)
        return a.getLength(s)

    for x in np.linspace(0.07, 0.1, 301):
        d.joint("T12_L1_FE").qpos[0] = x
        B = project(m, d)
        h = 1e-6
        yield dict(
            rad=x,
            host_mm=1000 * d.actuator_length[i],
            donor_mm=1000 * length(x),
            host_arm_mm=1000 * arms(m, d, B)[i, col],
            donor_arm_mm=1000 * (length(x - h) - length(x + h)) / (2 * h),
            points=d.ten_wrapnum[m.actuator_trnid[i, 0]],
        )


if __name__ == "__main__":
    for f in [survey, replay]:
        rows = list(f(Path(sys.argv[1])))
        with (Path(sys.argv[2]) / (f.__name__ + ".csv")).open("w") as out:
            w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        k: format(v, ".10g") if isinstance(v, float) else v
                        for k, v in r.items()
                    }
                )
