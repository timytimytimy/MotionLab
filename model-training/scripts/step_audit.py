"""Independent spine: compare every integrator step with the original 10 ms gate."""

import json
import sys
from pathlib import Path

import numpy as np
from abdomen import mapped, reference
from standing_cpu import controller, fit, trial


def probe(m, ms, kg, *, lumbar_scale=None):
    m.opt.timestep = ms / 1000
    d, _ = fit(m)
    for s in "rl":
        d.xfrc_applied[m.body("lunate_" + s).id, 2] = -kg * 9.81 / 2
    policy = controller(
        m, d, thoracolumbar=True, online=True, lumbar_scale=lumbar_scale
    )
    data = []
    deviations = []
    if lumbar_scale is not None:
        rows = [
            i
            for i, j in enumerate(m.eq_obj1id)
            if m.joint(j).name.startswith(
                ("L1_L2_", "L2_L3_", "L3_L4_", "L4_L5_", "Abs_r3")
            )
        ]
        if len(rows) != 13:
            raise ValueError("chart rows")
        child = m.jnt_qposadr[m.eq_obj1id[rows]]
        master = m.jnt_qposadr[m.eq_obj2id[rows]]
        ratio = m.eq_data[rows, 1]

    def record(state, support):
        if lumbar_scale is not None:
            deviations.append(np.abs(state.qpos[child] - state.qpos[master] * ratio))
        data.append(
            [
                state.time,
                np.linalg.norm(state.qvel[:3]),
                sum(support.values()),
                state.joint("T12_L1_FE").qpos[0],
            ]
        )

    row, _ = trial(m, d, policy, observer=record)
    if deviations:
        peak = np.rad2deg(np.max(deviations, axis=0))
        row["peak_chart_deviation_deg"] = {
            m.joint(m.eq_obj1id[k]).name: v for k, v in zip(rows, peak)
        }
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
