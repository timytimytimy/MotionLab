"""Check both actual hand collision sets along the presolved two-hand reach."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from source_reach import SourceReach, solve


def scan(folder, log):
    src = SourceReach(folder, True)
    m = src.m
    rows = list(map(json.loads, log.read_text().splitlines()))
    heights = np.array([r["height_m"] for r in rows])
    poses = np.array([r["pose"] for r in rows])
    if not np.all(np.diff(heights) > 0):
        raise ValueError("order")
    z = np.linspace(heights[0], heights[-1], 201)
    replay = np.array([np.interp(z, heights, x) for x in poses.T]).T
    removed = set(duplicates(m))
    shaft = m.geom("shaft").id
    hands = {}
    for s in "rl":
        bodies = {m.body("lunate_" + s).id}
        for i in range(m.nbody):
            if m.body_parentid[i] in bodies:
                bodies.add(i)
        hands[s] = [
            g
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in bodies
            and m.geom_contype[g]
            and g not in removed
            and m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE
        ]
        if not hands[s]:
            raise ValueError(s)
    stats = []

    def record(m, d, h):
        for s, geoms in hands.items():
            gaps = []
            for g in geoms:
                # The closest point projects onto the shaft interior in every sampled frame.
                a = d.geom_xmat[g].reshape(3, 3)[:, 2]
                radius, span = m.geom_size[g, :2]
                delta = d.geom_xpos[g] - d.geom_xpos[shaft]
                if abs(delta[1]) + span + radius > m.geom_size[shaft, 1]:
                    raise ValueError("endcap")
                x = delta[[0, 2]]
                v = a[[0, 2]]
                step = np.clip(-v @ x / max(v @ v, 1e-18), -span, span)
                gap = np.linalg.norm(x + step * v) - radius - m.geom_size[shaft, 0]
                gaps.append(1000 * gap)
            i = int(np.argmin(gaps))
            stats.append(
                dict(
                    side=s,
                    h=h,
                    geoms=len(geoms),
                    min_gap_mm=gaps[i],
                    owner=m.body(m.geom_bodyid[geoms[i]]).name,
                    penetrating=sum(int(x < 0) for x in gaps),
                    elbow=d.joint("elbow_flex_" + s).qpos[0],
                )
            )

    for r in solve(
        m,
        stance=True,
        avoid=True,
        heights=z,
        replay=replay,
        straight_target=True,
        source_chart=src,
        record=record,
    ):
        for x in stats[-2:]:
            yield dict(
                **x, proxy_mm=r["peak_grip_mm"], range_excess=r["max_range_excess"]
            )


if __name__ == "__main__":
    for r in scan(*map(Path, sys.argv[1:3])):
        print(json.dumps(r))
