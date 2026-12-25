"""Stateful CPU instrument for causal controls. No reference or task reward."""

import numpy as np
from combined_drive import Combined
from joint_start import Joint
from native_contact import integrate
from shoulder_seed import Transfer
from support_clock import Clock


class Live:
    def __init__(self, joint, windows):
        self.joint = joint
        self.windows = windows

    def bind(self, m, ids, names, initial, h, ticks):
        self.names = tuple(names) + tuple(self.joint.forces)
        self.drive = Combined(
            self.joint, self.names, np.zeros((self.windows, 436)), 0.01
        )
        self.drive.bind(m, ids, names, initial, h, ticks)
        self.repeat = self.drive.base.repeat

    def accept(self, u):
        self.u = u

    def advance(self, k, act):
        return self.drive.advance(k, act, command=self.u)


class Session:
    def __init__(self, folder, lib, ms, windows):
        if type(windows) is not int or windows <= 0 or ms not in (0.25, 0.5, 1):
            raise ValueError("clock")
        self.args = folder, lib, ms, windows
        self.run = None

    def close(self):
        if self.run is not None:
            self.run.close()
            self.run = None

    def reset(self):
        self.close()
        folder, lib, ms, windows = self.args
        j = Joint(folder)
        self.clock = Clock()
        self.live = Live(j, windows)
        self.run = integrate(
            folder,
            lib,
            ms,
            "elliptic",
            windows * 10,
            j,
            joint_start=True,
            initial_pose=Transfer(folder, chart="source"),
            preserve_chart=True,
            before_step=self.clock.before,
            observer=self.clock.after,
            excitation=self.live,
            interactive=True,
        )
        return self._receive(None)[0]

    def _receive(self, u):
        try:
            k, d, stop, end = self.run.send(u)
            self.names = self.live.names
            act = self.live.drive.history[-1]
            if (
                not np.isfinite(np.r_[d.qpos, d.qvel, act]).all()
                or self.clock.steps != k
            ):
                raise RuntimeError("invalid physical state")
            obs = {
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "activation": act.copy(),
            }
            rows = (
                ()
                if not k or stop
                else tuple(
                    dict(r) for r in self.clock.finish(k // self.live.repeat)[-2:]
                )
            )
            if stop or end:
                self.close()
            return (
                obs,
                bool(stop),
                bool(end and not stop),
                {"substep": k, "time_s": float(d.time), "support": rows},
            )
        except BaseException:
            self.close()
            raise

    def step(self, action):
        if self.run is None:
            raise RuntimeError("reset required")
        u = np.array(action, dtype=float, copy=True)
        if u.shape != (436,) or not np.all((0 <= u) & (u <= 1)):
            raise ValueError("invalid excitation")
        return self._receive(u)
