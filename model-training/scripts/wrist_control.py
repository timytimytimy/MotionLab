"""Inverse dynamics of the two movable wrist axes. Input only via muscle excitation."""

import copy
import json
import sys

import numpy as np
from floor_grip import model, run
from muscle_qp import allocate
from standing_cpu import torque_map


def control(m, side, chart=None, reaction=None):
    keys = ["ECRB", "ECRL", "ECU", "FCR", "FCU"]
    ids = np.array([m.actuator(k + ("_left" if side == "l" else "")).id for k in keys])
    if {m.joint(i).name for i in [1, 2]} != {"flexion_" + side, "deviation_" + side}:
        raise ValueError("wrist")

    def recruit(m, d):
        work = copy.copy(d)
        passive, A = torque_map(m, work)
        target = (
            d.qfrc_bias
            - d.qfrc_passive
            - passive
            - A @ d.ctrl
            + A[:, ids] @ d.ctrl[ids]
        )
        if reaction is not None:
            target -= reaction
        if chart is not None:
            P, _ = chart.basis()
            A, target = P.T @ A, P.T @ target
        d.ctrl[ids] = allocate(A[1:3, ids], target[1:3], np.zeros(len(ids)))

    return recruit


def sweep(side):
    for kg in [5, 10]:
        m = model(side, kg, wrist=True)
        for ms in [2, 1]:
            for release in [False, True] if kg == 5 else [False]:
                yield dict(
                    kg=kg,
                    release=release,
                    **run(m, side, ms, release=release, feedback=control(m, side)),
                )


if __name__ == "__main__":
    for r in sweep(sys.argv[1]):
        print(json.dumps(r), flush=True)
