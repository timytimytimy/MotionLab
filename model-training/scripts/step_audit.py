"""Independent spine: compare every integrator step with the original 10 ms gate."""

import json
import sys
from pathlib import Path

import numpy as np
from abdomen import mapped, reference
from standing_cpu import controller, fit, trial


def probe(m, ms, kg):
    m.opt.timestep = ms / 1000
    d, _ = fit(m)
    for s in "rl":
        d.xfrc_applied[m.body("lunate_" + s).id, 2] = -kg * 9.81 / 2
    policy = controller(m, d, thoracolumbar=True, online=True)
    data = []

    def record(state, support):
        data.append(
            [
                state.time,
                np.linalg.norm(state.qvel[:3]),
                sum(support.values()),
                state.joint("T12_L1_FE").qpos[0],
            ]
        )

    row, _ = trial(m, d, policy, observer=record)
    a = np.array(data)
    return dict(
        ms=ms,
        kg=kg,
        **row,
        speed_peak=a[a[:, 1].argmax()].tolist(),
        normal_peak=a[a[:, 2].argmax()].tolist(),
        normal_impulse_Ns=a[:-1, 2].sum() * ms / 1000,
        trace=a[:: round(10 / ms)].tolist(),
    )


if __name__ == "__main__":
    with mapped(reference(Path(sys.argv[1]))) as m:
        for ms in (2, 1, 0.5, 0.25):
            for kg in (5, 0, 40):
                print(json.dumps(probe(m, ms, kg), allow_nan=False), flush=True)
