"""Decompose external torques and first native shoulder stop event. Pre-step q is cached."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, SC
from joint_start import Joint
from native_contact import native
from native_report import save


def record(folder, lib, ms, mode):
    q = Joint(folder)
    q.balanced = mode == "reserve"
    q.economy = mode == "economy"
    names = [k + "_" + side for side in "rl" for k in SC + AC]
    log = []

    def capture(t, b, d, act, state, F):
        log.append([d.qpos.copy(), d.qvel.copy()])

    def observe(m, d, t):
        pos, vel = log.pop()
        lim = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        tau = np.bincount(
            d.efc_id[lim], weights=abs(d.efc_force[lim]), minlength=m.njnt
        )
        js = [m.joint(n).id for n in names]
        idx = m.jnt_dofadr[js]
        angle = pos[m.jnt_qposadr[js]]
        margin = np.minimum(angle - m.jnt_range[js, 0], m.jnt_range[js, 1] - angle)
        histories.append(
            np.stack(
                [
                    angle,
                    margin,
                    vel[idx],
                    d.qacc[idx],
                    d.qfrc_applied[idx],
                    d.qfrc_bias[idx],
                    d.qfrc_passive[idx],
                    tau[js],
                ]
            )
        )

    histories = []
    r = native(
        folder,
        lib,
        ms,
        "elliptic",
        500,
        q,
        observer=observe,
        muscle_observer=capture,
        joint_start=True,
    )
    assert len(histories) == round(500 / ms)
    for i, n in enumerate(names):
        x, g, v, a, u, b, p, f = np.array(histories)[:, :, i].T
        active = np.flatnonzero(f > 1e-8)
        J = sum(f) * ms * 0.001
        np.testing.assert_allclose(J, r["limits"][n], atol=1e-10)
        yield dict(
            mode=mode,
            ms=ms,
            name=n,
            start_deg=np.degrees(x[0]),
            initial_margin_deg=np.degrees(g[0]),
            min_margin_deg=np.degrees(g.min()),
            initial_torque_Nm=u[0] - b[0] + p[0],
            initial_accel=a[0],
            first_ms=active[0] * ms if len(active) else "",
            duration_ms=len(active) * ms,
            peak_Nm=max(f),
            impulse_Nms=J,
        )


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "stop" + sys.argv[4] + sys.argv[5],
        list(record(Path(sys.argv[1]), sys.argv[2], float(sys.argv[4]), sys.argv[5])),
    )
