"""Paired, multi-axis path challenges. These are geometry tests, not recorded lifts."""

import json
import sys
from pathlib import Path

import numpy as np
from body_variant import AC, SC, build
from dn_compare import Case, alias, axes, source
from lumbar_chart import restore_chart
from mechanics import ARM, TRUNK, independent, project, setup
from moving_routes import Routes
from path_inventory import refs, topology
from side_check import correct
from trunk_frames import variant


def tests(c, folder):
    m = variant(folder)
    correct(m)
    restore_chart(m, folder)
    routes = Routes(m, folder / "mob7.osim")
    ref = refs(folder)
    o, lengths = source(folder, "arm")
    arms = [n for n in c.names if alias(n) in o]
    names = [
        n for n in arms if any(v[0] != "PathPoint" for v in ref[alias(n)]["points"])
    ]
    if len(names) != 36:
        raise ValueError(names)
    pairs = axes("arm")[1]
    d, _ = setup(m, 0)
    allids = [m.actuator(n).id for n in c.names]
    aid = [m.actuator(n).id for n in names]
    did = [c.names.index(n) for n in names]
    rows = []
    for u in np.linspace(0, 1, 201):
        for k, v in zip(
            ARM,
            [
                10 + 60 * u,
                10 + 100 * u,
                10 - 40 * u,
                10 + 105 * u,
                -60 + 120 * u,
                5 - 10 * u,
                -25 + 40 * u,
            ],
        ):
            for side in "rl":
                d.joint(k + "_" + side).qpos[0] = np.deg2rad(v)
        project(m, d)
        L = c.eval(c.pose(m, d))[0]
        goal = lengths({v: d.joint(k).qpos[0] for k, v in pairs.items()}, names)
        cand = d.actuator_length.copy()
        for i in routes.routes:
            cand[i] = routes.geometry(m, d, i)[0]
        rows.append(np.stack([goal, d.actuator_length[aid], L[did], cand[aid]]))
    arr = np.array(rows)
    special = {
        n: dict(
            mae_mm=np.mean(abs(arr[:, 1:, i] - arr[:, :1, i]), axis=0).tolist(),
            peak_step_mm=np.max(abs(np.diff(arr[:, :, i], axis=0)), axis=0).tolist(),
        )
        for i, n in enumerate(names)
    }
    for v in special.values():
        for k in v:
            v[k] = [1000 * x for x in v[k]]
    switch = []
    for name, key, threshold in [
        ("BRA", "elbow_flex_r", 0.813149),
        ("PT", "pro_sup_r", 0.509636),
    ]:
        d, _ = setup(m, 0)
        i = c.names.index(name)
        for h in (1e-3, 1e-5, 1e-7):
            vals = []
            for q in (threshold - h, threshold + h):
                d.joint(key).qpos[0] = q
                project(m, d)
                vals.append(
                    [
                        lengths(
                            {v: d.joint(k).qpos[0] for k, v in pairs.items()}, [name]
                        )[0],
                        d.actuator_length[allids[i]],
                        c.eval(c.pose(m, d))[0][i],
                    ]
                )
            switch.append(
                dict(name=name, h=h, step_mm=(1000 * np.diff(vals, axis=0)[0]).tolist())
            )
    # Detect inside endpoints on a joint challenge spanning trunk, hand, leg and shoulder.
    fields = []
    for i in allids:
        pts, ws = topology(m, i)
        for j, g, _, shape, _, r in ws:
            for k in (j, j + 1):
                fields.append(
                    (i, m.site(pts[k][0]).id, m.geom(g).id, shape == "sphere", r)
                )
    ids, site, geom, sphere, radius = map(np.asarray, zip(*fields))
    gaps = np.full(len(fields), np.inf)
    d, _ = setup(m, 0)
    base = d.qpos.copy()
    dif = setup(m, 2)[0].qpos - base
    shapes = []
    for u in np.linspace(0, 1, 201):
        d.qpos[:] = base + dif * u
        for n, x in zip(TRUNK, [-0.10, 0.01, 0.01, 0, 0, 0]):
            d.joint(n).qpos[0] = u * x
        project(m, d)
        uvw = np.einsum(
            "ij,ijk->ik",
            d.site_xpos[site] - d.geom_xpos[geom],
            d.geom_xmat[geom].reshape(-1, 3, 3),
        )
        uvw[~sphere, 2] = 0
        gaps = np.minimum(gaps, np.linalg.norm(uvw, axis=1) - radius)
        shapes.append(d.actuator_length[allids].copy())
    inside = {
        m.actuator(i).name: float(1000 * min(gaps[ids == i]))
        for i in np.unique(ids)
        if min(gaps[ids == i]) < 0
    }
    peak = np.max(abs(np.diff(shapes, axis=0)), axis=0)
    return dict(
        special=special,
        switch=switch,
        inside_mm=inside,
        max_step_mm=max(peak) * 1000,
        peak_channel=c.names[np.argmax(peak)],
    )


def free(folder):
    m = build(True)
    routes = Routes(m, folder / "mob7.osim")
    d, _ = setup(m, 1)
    worst = 0
    for frac in (0.15, 0.45, 0.75):
        for s in "rl":
            for n in SC + AC:
                k = n + "_" + s
                d.joint(k).qpos[0] = np.interp(frac, [0, 1], m.joint(k).range)
        B = project(m, d)
        for i in routes.routes:
            G = routes.geometry(m, d, i)[1] @ B
            for s in "rl":
                for n in SC + AC:
                    k = n + "_" + s
                    q = d.joint(k).qpos[0]
                    vals = []
                    for h in (-1e-6, 1e-6):
                        d.joint(k).qpos[0] = q + h
                        project(m, d)
                        vals.append(routes.geometry(m, d, i)[0])
                    d.joint(k).qpos[0] = q
                    project(m, d)
                    worst = max(
                        worst,
                        abs(
                            (vals[1] - vals[0]) / 2e-6
                            - G[list(independent(m)).index(m.joint(k).id)]
                        ),
                    )
    return worst


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(
        json.dumps(
            dict(**tests(Case(folder, sys.argv[2]), folder), free_fd=free(folder)),
            allow_nan=False,
        )
    )
