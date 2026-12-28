"""Physical observations for measuring teacher feedback and historical rollouts."""

import numpy as np
import torch

from motionlab.body.physics import independent, mj, tangent
from motionlab.data.web import FEET, angles, future, geom, kin


class Sensors:
    def __init__(self, m, stand):
        self.m = m
        self.stand = stand
        self.vid, self.qid = tangent(m)
        self.joint = m.jnt_qposadr[independent(m)]
        self.knee = [m.joint("knee_angle_" + s).qposadr[0] for s in "rl"]
        self.feet = [m.body(n).id for n in FEET]
        self.floor = m.geom("floor").id
        self.foot_map = {b: i // 2 for i, b in enumerate(self.feet)}
        d = geom(m, stand)
        self.c0 = d.subtree_com[1].copy()
        self.f0 = d.xpos[self.feet, :2].copy()
        self.yaw = angles(self.f0)

    def initial_contact(self, d):
        """There is no previous control interval at a fresh physical reset."""
        f = np.zeros(6)
        result = np.zeros(2)
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if self.floor not in (a, b):
                continue
            side = self.foot_map.get(self.m.geom_bodyid[b if a == self.floor else a])
            if side is not None:
                mj.mj_contactForce(self.m, d, j, f)
                result[side] += (1 if a == self.floor else -1) * (
                    f[:3] @ c.frame.reshape(3, 3)
                )[2]
        return result

    def read(self, ds):
        for d in ds:
            mj.mj_subtreeVel(self.m, d)
        q = np.stack([d.qpos for d in ds])
        v = np.stack([d.qvel for d in ds])
        com = np.stack([d.subtree_com[1] for d in ds]) - self.c0
        feet = np.stack([d.xpos[self.feet, :2] for d in ds])
        vel = np.stack([d.subtree_linvel[1] for d in ds])
        support = np.stack([d.sensordata for d in ds]).reshape(len(ds), 2, 2).sum(2)
        return {
            "q": q,
            "dq": v,
            "depth": -com[:, 2] * 1000,
            "xy": com[:, :2] * 1000,
            "com": com,
            "foot": (feet - self.f0) * 1000,
            "yaw": np.rad2deg(angles(feet) - self.yaw),
            "v": vel * 1000,
            "support": support,
            "knee": np.rad2deg(q[:, self.knee] - self.stand[self.knee]),
            "act": np.stack([d.act for d in ds]),
            "last": np.stack([d.ctrl for d in ds]),
        }

    def obs(self, s, goal, peak, rise, *, contact=None):
        x = kin(
            s["q"][:, self.qid] - self.stand[self.qid],
            s["dq"][:, self.vid],
            s["com"],
            goal,
            peak,
            rise,
        )
        sensor = np.column_stack(
            (
                s["act"],
                s["last"],
                s["foot"].reshape(len(x), 8) / 30,
                s["yaw"] / 15,
                (s["support"] if contact is None else contact) / 400,
                s["v"] / 500,
            )
        )
        return torch.from_numpy(np.column_stack((x, sensor)).astype("f"))

    def outcome(self, s):
        return future(s["q"][:, self.joint], s["com"])
