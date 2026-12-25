"""Friction-cone support function with measured normal loads, before moment balance."""

import json
import sys

import numpy as np
from wrist_control import control, model, run


def evaluate(side, kg, ms, intrinsic):
    m = model(side, kg, wrist=True)
    suffix = "" if side == "r" else "_left"
    ids = [
        m.actuator(k + str(j) + suffix).id for k in ("RI", "UI_UB") for j in range(2, 6)
    ]
    wrist = control(m, side)

    def feedback(m, d):
        if intrinsic:
            d.ctrl[ids] = d.ctrl[m.actuator("FDP2" + suffix).id]
        wrist(m, d)

    rod = m.geom("rod").id
    tail = []

    def observe(m, d, t, forces):
        if t < 1500:
            return
        normal = actual = bound = 0
        for c, F in zip(d.contact, forces):
            if rod not in c.geom:
                continue
            R = c.frame.reshape(3, 3)
            N = float(R[0] @ F)
            sign = 1 if c.geom[1] == rod else -1
            normal += N
            actual += sign * F[2]
            bound += N * (sign * R[0, 2] + np.linalg.norm(c.friction[:2] * R[1:, 2]))
        if actual > bound + 1e-4:
            raise ValueError("contact frame")
        tail.append(
            [
                normal,
                actual,
                bound,
                float(bound < kg * 9.81),
                sum(abs(d.actuator_force[ids])),
            ]
        )

    row = run(m, side, ms, feedback=feedback, wrench_observer=observe)
    N, F, U, frac, force = np.mean(tail, axis=0)
    return dict(
        side=side,
        kg=kg,
        ms=ms,
        intrinsic=intrinsic,
        normal_N=N,
        actual_rod_N=F,
        vertical_upper_N=U,
        insufficient_share=frac,
        interossei_tension_N=force,
        hand_N=row["mean_hand_N"],
        ground_peak_N=row["max_ground_N"],
        min_plate_mm=row["min_tail_plate_mm"],
    )


if __name__ == "__main__":
    for kg in [5, 10]:
        for ms in [2, 1]:
            for enable in (False, True):
                print(json.dumps(evaluate(sys.argv[1], kg, ms, enable)), flush=True)
