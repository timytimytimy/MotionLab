"""Early load-transfer diagnostics. Report the first loss of a static support bound separately from slip."""

import json

import mujoco as mj
import numpy as np
from wrist_control import control, model, run


def check(side, kg, ms):
    m = model(side, kg, wrist=True)
    rod = m.geom("rod").id
    rows = []

    def record(m, d, t, forces):
        if t < 250 or t >= 1000:
            return
        total = np.zeros(4)
        finger = np.zeros(6)
        ground = 0
        for c, F in zip(d.contact, forces):
            if rod not in c.geom:
                bodies = m.geom_bodyid[c.geom]
                load = m.body("load").id
                if 0 in bodies and load in bodies:
                    ground += F[2] * (1 if bodies[1] == load else -1)
                continue
            R = c.frame.reshape(3, 3)
            N = float(R[0] @ F)
            sign = 1 if c.geom[1] == rod else -1
            g = c.geom[0] if sign > 0 else c.geom[1]
            name = m.body(m.geom_bodyid[g]).name
            part = (
                1
                if "thumb" in name or name.startswith("firstmc")
                else int(name[0])
                if name[0] in "2345"
                else 0
            )
            finger[part] += N
            a, b = np.empty((2, 3, m.nv))
            for J, v in zip([a, b], c.geom):
                mj.mj_jac(m, d, J, None, c.pos, int(m.geom_bodyid[v]))
            speed = np.linalg.norm(R[1:] @ (b - a) @ d.qvel)
            total += [
                N,
                sign * F[2],
                N * (sign * R[0, 2] + np.linalg.norm(c.friction[:2] * R[1:, 2])),
                N * speed,
            ]
        normal, hand, bound, weighted = total
        rows.append(
            dict(
                t=t,
                normal=normal,
                hand=hand,
                bound=bound,
                ground=ground,
                slip=weighted * 1000 / normal if normal > 0 else None,
                digits=finger.tolist(),
                wrist=np.rad2deg(d.qpos[1:3]).tolist(),
            )
        )

    run(m, side, ms, feedback=control(m, side), wrench_observer=record)
    return dict(
        side=side,
        kg=kg,
        ms=ms,
        first_below_from_300ms=next(
            (x["t"] for x in rows if x["t"] >= 300 and x["bound"] < 9.81 * kg), None
        ),
        trace=[x for x in rows if x["t"] % 10 == 0],
    )


if __name__ == "__main__":
    for side in "rl":
        for kg in [5, 10]:
            for ms in [2, 1]:
                print(json.dumps(check(side, kg, ms)), flush=True)
