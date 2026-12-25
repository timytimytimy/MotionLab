"""Whole-body momentum residual of an unloaded rollout. Never correct a predicted state."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_checkpoint import identity
from body_session import Session
from impulse_audit import momentum
from native_report import save
from wm_fit import run


def inferred(m, x):
    if (
        m.body_subtreemass[0] != m.body_subtreemass[1]
        or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or np.any(m.dof_armature[:3])
    ):
        raise ValueError("single free body tree required")
    d = mj.MjData(m)
    p = []
    for state in x:
        d.qpos[:] = state[: m.nq]
        d.qvel[:] = state[m.nq : m.nq + m.nv]
        mj.mj_normalizeQuat(m, d.qpos)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        p.append(momentum(m, d)[0][2])
    return np.diff(p) - 0.01 * m.opt.gravity[2] * m.body_subtreemass[1]


def audit(folder, lib, root):
    s = Session(folder, lib, 1, 32, squat=True, fiber_start="static")
    s.reset()
    m = s.live.boundary[1].model
    with np.load(root / "203.npz", allow_pickle=False) as data:
        if data["model"] != identity(m, s.live):
            raise ValueError("unmatched configuration")
        x = data["x"]
        truth = data["impulse"].sum(-1)
    s.close()
    cases = {"physics": (x, truth)}

    def callback(model, start, action):
        import torch

        with torch.no_grad():
            y, w = model.rollout(start, action)
        cases["centered"] = (
            np.vstack((x[0], y[0].numpy())),
            w[0].numpy().astype(float).sum(-1),
        )

    list(run(root, True, callback))
    for mode, (states, support) in cases.items():
        total = inferred(m, states)
        for t, (predicted, via_com, target) in enumerate(
            zip(support, total, truth, strict=True), 1
        ):
            yield {
                "mode": mode,
                "tick": t,
                "direct_Ns": predicted,
                "momentum_Ns": via_com,
                "reference_Ns": target,
                "residual_Ns": predicted - via_com,
            }


if __name__ == "__main__":
    save(
        Path(sys.argv[4]),
        "momentum",
        list(audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))),
    )
