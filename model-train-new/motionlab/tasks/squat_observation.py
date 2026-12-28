"""Short, causal posture and load history shared by the sampler and native evaluation."""

import numpy as np

from motionlab.body.anatomy import FEET, measurements
from motionlab.body.physics import tangent, independent
from motionlab.models.short_history import HISTORY, INTERVAL
from motionlab.tasks.squat_progress import GOAL, PERIOD, HOLD


class Perception:
    def __init__(self, m, x, n):
        self.initial = x.copy()
        vid, self.qid = tangent(m)
        self.vid = vid + m.nq
        self.weight = m.body_mass.sum() * abs(m.opt.gravity[2])
        self.condition = (measurements(m, x) - [0.31, 0.40, 0.40, 0.2]) / [
            0.1,
            0.04,
            0.04,
            0.03,
        ]
        self.feet = [m.body(k).id for k in FEET]
        self.history = np.zeros((n, HISTORY, INTERVAL), np.float32)
        self.last = np.zeros((n, m.nu), np.float32)
        self.com = np.zeros((n, 3))
        self.velocity = np.zeros((n, 3))
        self.offsets = np.zeros((n, 8))
        self.force = np.zeros((n, 2))
        self.peak = np.zeros(n)
        self.prev = np.zeros((n, 36))
        self.ids = independent(m)
        self.idx = m.jnt_qposadr[self.ids]
        self.low, self.high = m.jnt_range[self.ids].T

    def reset(self, ids):
        for v in (
            self.history,
            self.last,
            self.com,
            self.velocity,
            self.offsets,
            self.force,
            self.peak,
            self.prev,
        ):
            v[ids] = 0

    def record(self, ids, com, offsets, loads):
        self.velocity[ids] = (com[ids] - self.com[ids]) * 100.0
        self.com[ids] = com[ids]
        self.offsets[ids] = offsets[ids].reshape(-1, 8)
        self.force[ids] = loads[ids]
        self.peak[ids] = np.maximum(self.peak[ids], self.com[ids, 2])

    def end_interval(self, ids, x, action):
        h = self.history
        h[ids, :-1] = h[ids, 1:]
        s = np.column_stack(
            (
                (x[ids][:, self.idx] - self.initial[self.idx]) / 0.1,
                self.com[ids] / 25,
                self.force[ids] / self.weight,
            )
        )
        h[ids, -1, :-1] = s - self.prev[ids]
        h[ids, -1, -1] = 1
        self.prev[ids] = s
        self.last[ids] = action[ids]

    def read(self, x):
        q = x[:, self.qid] - self.initial[self.qid]
        q[:, :3] /= 0.40
        body = np.broadcast_to(self.condition, (len(x), 4))
        return np.column_stack(
            (
                q,
                x[:, self.vid] / 5,
                x[:, -354:],
                self.last,
                self.com / [30, 30, GOAL],
                self.velocity / 500,
                self.offsets / 0.03,
                self.force / self.weight,
                self.peak / GOAL,
                np.ones(len(x)),
                body,
                self.history.reshape(len(x), -1),
            )
        ).astype("f")

    def privileged(self, x, progress):
        q = x[:, self.idx]
        margin = np.minimum(q - self.low, self.high - q).min(1)
        return np.column_stack(
            (margin, np.minimum(1, progress.hold / HOLD), 1 - progress.ticks / PERIOD)
        ).astype("f")


class IndependentController:
    """No score or demonstration access. Evaluate at the same physical times as training."""

    def __init__(self, m, x, actor):
        self.sensor = Perception(m, x, 1)
        self.model = actor
        self.loads = np.zeros((1, 2))
        self.commands = []
        self.observations = []

    def contact(self, f):
        self.loads[0] = f

    def __call__(self, d, x, i):
        import torch

        obs = self.sensor
        if i == 0:
            self.c0 = d.subtree_com[1].copy()
            self.f0 = d.xpos[obs.feet, :2].copy()
        else:
            obs.record(
                slice(None),
                1000 * (self.c0 - d.subtree_com[1])[None],
                (d.xpos[obs.feet, :2] - self.f0)[None],
                self.loads,
            )
        if i % 4 == 0:
            if i:
                obs.end_interval(slice(None), x[None], self.command[None])
            state = obs.read(x[None])
            self.observations.append(state)
            with torch.no_grad():
                self.command = (
                    self.model(torch.from_numpy(state)).sigmoid().numpy()[0].astype("d")
                )
            self.commands.append(self.command)
        return self.command
