"""Post-solve relative contact velocities at the same linearization as the rigid solver."""

import json
import sys
from collections import defaultdict

import mujoco as mj
import numpy as np
from wrist_control import control, model, run


def measure(side, kg, ms):
    m = model(side, kg, wrist=True)
    rod = m.geom("rod").id
    values = defaultdict(list)

    def watch(m, d, t, forces):
        for c, F in zip(d.contact, forces):
            if rod not in c.geom:
                continue
            R = c.frame.reshape(3, 3)
            normal, tx, ty = R @ F
            if normal < 0.01:
                continue
            a, b = np.empty((2, 3, m.nv))
            for J, g in zip([a, b], c.geom):
                mj.mj_jac(m, d, J, None, c.pos, int(m.geom_bodyid[g]))
            tangential = (R @ (b - a) @ d.qvel)[1:]
            util = np.linalg.norm(np.array([tx, ty]) / c.friction[:2]) / normal
            g = c.geom[0] if c.geom[1] == rod else c.geom[1]
            name = m.body(m.geom_bodyid[g]).name
            part = (
                "thumb"
                if "thumb" in name or name.startswith("firstmc")
                else name[0]
                if name[0] in "2345"
                else "palm"
            )
            phase = "close" if t < 300 else "lift" if t < 900 else "hold"
            values[(phase, part)].append(
                [normal, np.linalg.norm(tangential) * 1000, util, c.dist * 1000]
            )

    r = run(m, side, ms, feedback=control(m, side), wrench_observer=watch)
    for (phase, part), rows in sorted(values.items()):
        F, V, U, G = np.array(rows).T
        yield dict(
            side=side,
            kg=kg,
            ms=ms,
            phase=phase,
            part=part,
            normal_Ns=sum(F) * ms / 1000,
            weighted_speed_mm_s=np.average(V, weights=F),
            weighted_util=np.average(U, weights=F),
            max_gap_mm=max(G),
            near_edge_share=sum(F[U >= 0.99]) / sum(F),
            tail_hand_N=r["mean_hand_N"],
        )


if __name__ == "__main__":
    for kg in [5, 10]:
        for ms in [2, 1]:
            for r in measure(sys.argv[1], kg, ms):
                print(json.dumps(r), flush=True)
