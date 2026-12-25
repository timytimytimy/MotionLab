"""Track rod wrench about its COM with the v6 wrist policy; no change to forces."""

import json
import sys

import numpy as np
from wrist_control import control, model, run


def diagnose(side, kg, ms):
    m = model(side, kg, wrist=True)
    records = []

    def record(m, d, t, forces):
        load = m.body("load").id
        center = d.body("load").xipos
        axis = d.geom("rod").xmat.reshape(3, 3)[:, 2]
        hand = np.zeros(6)
        floor = np.zeros(6)
        for c, F in zip(d.contact, forces):
            body = m.geom_bodyid[c.geom]
            if load not in body:
                continue
            f = F * (1 if body[1] == load else -1)
            w = floor if 0 in body else hand
            w[:3] += f
            w[3:] += np.cross(c.pos - center, f)
        wrist = d.body("lunate_" + side)
        dist = (wrist.xpos - center) @ axis
        records.append(
            [
                t,
                np.rad2deg(np.arcsin(np.clip(axis[2], -1, 1))),
                dist * 1000,
                hand[2],
                floor[2],
                hand[4],
                floor[4],
                np.linalg.norm((hand + floor)[3:]),
            ]
        )

    row = run(m, side, ms, feedback=control(m, side), wrench_observer=record)
    tail = np.array(records)[int(1500 / ms) :]
    return dict(
        side=side,
        kg=kg,
        ms=ms,
        tail=tail.mean(0).tolist(),
        trace=records[:: int(50 / ms)],
        min_tail_mm=row["min_tail_plate_mm"],
    )


if __name__ == "__main__":
    for kg in [5, 10]:
        for ms in [2, 1]:
            print(json.dumps(diagnose(sys.argv[1], kg, ms)), flush=True)
