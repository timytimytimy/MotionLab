"""Replay CPU145 and separate the native normal's spring, velocity and acceleration terms."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_native import RibTrial


def run(src, dest, ms):
    e = RibTrial(posture="girdle", ms=ms, horizon=150)
    try:
        o, _ = e.reset(seed=7)
        z = np.load(src / f"feedback-{ms}-native.npz")
        np.testing.assert_array_equal(o, z["obs"][0])
        surface = e.surface
        prev = surface.measure
        rows = []

        def audit(m, d, active):
            prev(m, d, active)
            jacacc = np.empty(d.nefc)
            mj.mj_mulJacVec(m, d, jacacc, d.qacc)
            for i in range(d.ncon - len(active), d.ncon):
                j = d.contact[i].efc_address
                k, b, imp, _ = d.efc_KBIP[j]
                v = d.efc_vel[j]
                pieces = np.array(
                    [k * imp * (d.efc_margin[j] - d.efc_pos[j]), -b * v, -jacacc[j]]
                )
                if abs(pieces[0] + pieces[1] - d.efc_aref[j]) > 1e-7:
                    raise ValueError((pieces, d.efc_aref[j]))
                components = pieces / d.efc_R[j]
                total = d.efc_force[j]
                error = abs(max(0.0, components.sum()) - total)
                if error > 1e-6:
                    raise ValueError(error)
                if total == 0:
                    components[:] = 0
                rows.append([d.time * 1e3, error, total * v, *list(components * v)])

        surface.measure = audit
        for ix, a in enumerate(z["commands"], 1):
            obs, _, t, l, info = e.step(a)
            np.testing.assert_array_equal(obs, z["obs"][ix])
            if t or l != (ix == 150) or not info["valid_transition"]:
                raise ValueError("replay")
        if e.lock != 150:
            raise ValueError("standing")
        data = np.array(rows)

        def sums(x):
            total, k, b, acc = x[:, 2:].sum(0) * ms * 0.001
            return {
                "work_J": total,
                "position_J": k,
                "velocity_J": b,
                "acceleration_J": acc,
            }

        result = dict(
            ms=ms,
            ticks=e.lock,
            rows=len(data),
            force_error_N=data[:, 1].max(),
            **sums(data),
        )
        print(result, flush=True)
        result["windows"] = [
            dict(
                start_ms=t,
                **sums(data[(data[:, 0] >= t - 1e-7) & (data[:, 0] < t + 100 - 1e-7)]),
            )
            for t in range(0, 1500, 100)
        ]
        (dest / f"native-{ms}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--ms", type=float, nargs="+", default=[0.5, 0.25])
    a = p.parse_args()
    a.dest.mkdir(exist_ok=True, parents=True)
    for ms in a.ms:
        run(a.src, a.dest, ms)
