"""Cross-check a live 100 Hz feedback stream by replaying in reverse column order."""

import sys
from pathlib import Path

import numpy as np
from body_session import Session
from combined_drive import Combined
from joint_start import Joint
from native_contact import native
from native_report import save
from shoulder_seed import Transfer
from support_clock import Clock


def compare(folder, lib, ms):
    s = Session(folder, lib, ms, 3)
    obs = s.reset()
    online = []
    actions = []
    for i in range(3):
        cmd = obs["activation"].copy()
        if i == 1:
            cmd[[0, 416]] = 1 - cmd[[0, 416]]
        actions.append(cmd)
        obs, stop, end, info = s.step(cmd)
        if stop or end != (i == 2):
            raise ValueError("unexpected stop")
        online.append((obs, info))
    j = Joint(folder)
    replay = Combined(j, s.names[::-1], np.asarray(actions)[:, ::-1], 0.01)
    clock = Clock()
    states = []

    def after(m, d, t):
        clock.after(m, d, t)
        if clock.steps % clock.n == 0:
            states.append((d.qpos.copy(), d.qvel.copy(), replay.history[-1].copy()))

    native(
        folder,
        lib,
        ms,
        "elliptic",
        30,
        j,
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        excitation=replay,
        before_step=clock.before,
        observer=after,
    )
    rows = clock.finish(3)
    for i, ((obs, info), state) in enumerate(zip(online, states, strict=True)):
        if tuple(rows[2 * i : 2 * i + 2]) != info["support"]:
            raise ValueError("support")
        errors = {}
        for key, x in zip(("qpos", "qvel", "activation"), state, strict=True):
            np.testing.assert_array_equal(x, obs[key])
            errors[key + "_max_error"] = abs(x - obs[key]).max()
        yield {
            "ms": ms,
            "window": i + 1,
            "steps": info["substep"],
            **errors,
            "right_N": next(r["avg_N"] for r in info["support"] if r["side"] == "r"),
            "left_N": next(r["avg_N"] for r in info["support"] if r["side"] == "l"),
            "base_response": obs["activation"][0] - actions[0][0],
            "shoulder_response": obs["activation"][416] - actions[0][416],
        }


if __name__ == "__main__":
    folder, lib, out = sys.argv[1:]
    save(
        Path(out),
        "session",
        [r for ms in (1, 0.5, 0.25) for r in compare(Path(folder), lib, ms)],
    )
