"""Eliminate two midcarpal angles exactly, including curvature and contact pullback."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from exact_joints import Exact
from wrist_control import control, model, run


class Wrist:
    def __init__(self, ex, side):
        self.ex = ex
        self.side = side
        self.names = [
            n + "_" + side
            for n in ("deviation", "flexion", "wrist_hand_r1", "wrist_hand_r3")
        ]

    def install(self, s):
        for i, n in enumerate(self.names):
            src = self.ex.m.joint(n)
            j = (
                s.joint(n)
                if i < 2
                else s.body("capitate_" + self.side).add_joint(
                    name=n, type=mj.mjtJoint.mjJNT_HINGE, range=src.range
                )
            )
            j.axis = src.axis

    def bind(self, m):
        self.m = m
        self.rows = [int(m.joint(n).dofadr[0]) for n in self.names]
        if self.rows != [1, 2, 3, 4]:
            raise ValueError(self.rows)
        self.P = np.delete(np.eye(m.nv), [3, 4], axis=1)
        self.f = [self.ex.curves[n][1] for n in self.names]
        self.curvature = np.zeros(m.nv)

    def reset(self, d):
        self.q = np.zeros(2)
        self.speed = np.zeros(self.m.nv - 2)
        self.update(d)

    def limits(self, d):
        return np.vstack(
            [
                self.m.jnt_range[1:3] - self.q[:, None],
                self.m.jnt_range[5:-1] - d.qpos[5:-7, None],
            ]
        )

    def update(self, d):
        for k, f in enumerate(self.f):
            i = k % 2
            x = os.Vector(1, self.q[i])
            d.qpos[1 + k] = f.calcValue(x)
            self.P[k + 1, i + 1] = f.calcDerivative([0], x)
            self.curvature[k + 1] = f.calcDerivative([0, 0], x) * self.speed[i + 1] ** 2
        d.qvel[1:] = (self.P @ self.speed)[1:]

    def basis(self):
        return self.P, self.curvature

    def advance(self, d, h):
        self.speed[0] = d.qvel[0]
        d.qvel[:] = self.P @ self.speed
        mj.mj_integratePos(self.m, d.qpos, d.qvel, h)
        self.q += h * self.speed[1:3]
        self.update(d)


def trial(ex, s, kg, ms, mode, record=None, release=False, swept=False, observer=None):
    chart = Wrist(ex, s) if mode != "single" else None
    m = model(s, kg, wrist=True, chart=chart)
    fb = control(m, s, chart if mode == "dual" else None)
    return dict(
        mode=mode,
        kg=kg,
        release=release,
        **run(
            m,
            s,
            ms,
            record=record,
            feedback=fb,
            chart=chart,
            release=release,
            swept=swept,
            wrench_observer=observer,
        ),
    )


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for side in sys.argv[2]:
        for ms in [2, 1, 0.5]:
            for kg in [5, 10]:
                for mode in ["dual", "single", "unprojected"]:
                    print(
                        json.dumps(trial(ex, side, kg, ms, mode), allow_nan=False),
                        flush=True,
                    )
            print(json.dumps(trial(ex, side, 5, ms, "dual", release=True)), flush=True)
