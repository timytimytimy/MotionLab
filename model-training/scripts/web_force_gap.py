"""Offline force decomposition on identical reference lengths, without a rollout."""

import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from fiber_fixedpoint import stationary
from mechanics import arms
from rib_backward import DiscreteTrial


def audit(root, goal):
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    e.reset(seed=7)
    try:
        tag = f"native-35-{goal}.npz"
        with (
            np.load(root / "native" / tag) as source,
            np.load(root / "check" / tag) as f,
            (root / f"force-gap-{goal}.csv").open("w") as out,
        ):
            m = e.m
            d = mj.MjData(m)
            live = e.session.live
            b = e.session.cache["reset"][0]
            fiber = live.boundary[2].copy()
            x = live.drive.history[0][:416].copy()
            up, down, _ = live.drive.base.params.T
            q = source["qpos"]
            np.testing.assert_array_equal(q[0], e.fk.qpos)
            np.testing.assert_array_equal(f["names"], e.session.names)
            us = f["u"]
            targets = dict(zip(f["grid"], f["targets"], strict=True))
            axes = ["hip_flexion", "knee_angle", "ankle_angle"]
            idx = [[int(m.joint(n + "_" + s).dofadr[0]) for s in "rl"] for n in axes]
            writer = csv.writer(out)
            writer.writerow(
                [
                    "time_ms",
                    "axis",
                    "target_Nm",
                    "activation_gap_Nm",
                    "fiber_gap_Nm",
                    "dynamic_Nm",
                ]
            )
            previous = None
            for i, row in enumerate(q):
                d.qpos[:] = row
                mj.mj_step1(m, d)
                b.routes.apply(m, d)
                length = d.actuator_length[b.ids].copy()
                if i:
                    u = us[i - 1, :416]
                    for j in range(20):
                        L = previous + (length - previous) * (j / 20)
                        fiber, _, err = b.case.step(L, fiber, x, 0.0005)
                        if abs(err).max() > 1e-6:
                            raise ValueError("fiber solve")
                        scale = 0.5 + 1.5 * x
                        x += (
                            0.0005 * (u - x) / np.where(u > x, up * scale, down / scale)
                        )
                    np.testing.assert_allclose(
                        x, f["act"][i - 1, :416], atol=1e-12, rtol=0
                    )
                previous = length
                if i not in targets:
                    continue
                R = arms(m, d, np.eye(m.nv))[b.ids].T
                # Project knee secondary coordinates through the same derivative as forward.
                d.qvel[:] = 0
                live.knee.chart(d)
                B = live.knee.P.T @ R
                tau = np.array(
                    [B[[live.knee.ids[j] for j in pair]].mean(0) for pair in idx]
                )
                wanted = tau @ stationary(b.case, length, targets[i][:416])[1]
                equilibrium = tau @ stationary(b.case, length, x)[1]
                dynamic = tau @ b.case.step(length, fiber, x, 0.0005)[1]
                for k, n in enumerate(axes):
                    writer.writerow(
                        [
                            10 * i,
                            n,
                            wanted[k],
                            equilibrium[k] - wanted[k],
                            dynamic[k] - equilibrium[k],
                            dynamic[k],
                        ]
                    )
    finally:
        e.close()


if __name__ == "__main__":
    import sys

    audit(Path(sys.argv[1]), int(sys.argv[2]))
