"""Lateral assignment at neutral, no force or ROM changes. All lengths in metres."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from mechanics import independent, project, setup
from paired_mechanics import FILES, axes, digest, paired
from path_inventory import topology
from trunk_frames import variant


def swap(m):
    # These are private path sites, not shared tendons.
    for j in (1, 2):
        a, b = [m.site(f"rect_abd_{s}_rect_abd_{s}-P{j}") for s in "rl"]
        if a.bodyid[0] != b.bodyid[0] or not np.allclose(a.pos, b.pos * [1, 1, -1]):
            raise ValueError("asymmetric sites")
        a.pos[:], b.pos[:] = b.pos.copy(), a.pos.copy()


def correct(m):
    swap(m)
    left, right = [topology(m, m.actuator("LTpT_T12_" + s).id)[0] for s in "lr"]
    if len(left) != 5 or [p[1:] for p in left] != [p[1:] for p in right]:
        raise ValueError("recheck upstream")
    for v in left:
        site = m.site(v[0])
        if (
            sum((m.wrap_type == mj.mjtWrap.mjWRAP_SITE) & (m.wrap_objid == site.id))
            != 1
        ):
            raise ValueError("shared site")
        site.pos[2] *= -1


def sides(m):
    d, _ = setup(m, 0)
    for j in independent(m):
        d.joint(m.joint(j).name).qpos[0] = 0
    project(m, d)
    pelvis = d.body("sacrum")
    z = pelvis.xmat.reshape(3, 3)[:, 2]
    if z @ (d.body("humerus_r").xpos - pelvis.xpos) < 0:
        raise ValueError("axis")
    for i in range(m.nu):
        name = m.actuator(i).name
        sign = -1 if name.endswith(("_left", "_l")) else 1
        sites, _ = topology(m, i)
        yield name, [float(sign * z @ (d.site(v[0]).xpos - pelvis.xpos)) for v in sites]


def domain(m, folder):
    f, h = FILES["torso"]
    if digest(folder / f) != h:
        raise ValueError(f)
    os.Logger.setLevelString("error")
    o = os.Model(str(folder / f))
    o.initSystem()
    pairs = axes("torso")[1]
    limits = {
        k: (
            o.getCoordinateSet().get(n).getRangeMin(),
            o.getCoordinateSet().get(n).getRangeMax(),
        )
        for k, n in pairs.items()
    }
    for p in range(5):
        d, _ = setup(m, p)
        ids = [m.actuator("rect_abd_" + s).id for s in "rl"]
        t = m.actuator_trnid[ids, 0]
        rows = []
        for q in np.linspace(*limits["flex_extension"], 401):
            d.joint("flex_extension").qpos[0] = q
            project(m, d)
            if all(lo <= d.joint(n).qpos[0] <= hi for n, (lo, hi) in limits.items()):
                rows.append([q, *d.actuator_length[ids], *d.ten_wrapnum[t]])
        if len(rows) < 2:
            raise ValueError(p)
        arr = np.array(rows)
        yield dict(
            p=p,
            count=len(rows),
            bounds=[rows[0][0], rows[-1][0]],
            max_step=np.max(abs(np.diff(arr[:, 1:3], axis=0))),
            max_nodes=np.max(arr[:, 3:]),
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    m = variant(folder)
    original = dict(sides(m))
    correct(m)
    print(
        json.dumps(
            dict(
                neutral=original,
                domain=list(domain(m, folder)),
                paired=[
                    x
                    for x in paired(m, folder, "torso")
                    if x["name"].startswith(("rect_abd", "LTpT_T12"))
                ],
            ),
            allow_nan=False,
        )
    )
