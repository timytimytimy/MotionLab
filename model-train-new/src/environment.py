"""Causal observations and on-policy physical transitions at 100 Hz."""

import numpy as np
import torch

from data import FEET, STARTS, angles, future, geom, kin
from physics import independent, mj, tangent
from reward import reward

PERIOD = 261


class Sensors:
    def __init__(self, m, stand):
        self.m = m
        self.stand = stand
        self.vid, self.qid = tangent(m)
        self.joint = m.jnt_qposadr[independent(m)]
        self.knee = [m.joint("knee_angle_" + s).qposadr[0] for s in "rl"]
        self.feet = [m.body(n).id for n in FEET]
        self.floor = m.geom("floor").id
        d = geom(m, stand)
        self.c0 = d.subtree_com[1].copy()
        self.f0 = d.xpos[self.feet, :2].copy()
        self.yaw = angles(self.f0)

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

    def obs(self, s, goal, peak, rise):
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
                s["support"] / 400,
                s["v"] / 500,
            )
        )
        return torch.from_numpy(np.column_stack((x, sensor)).astype("f"))

    def outcome(self, s):
        return future(s["q"][:, self.joint], s["com"])


class Batch:
    def __init__(self, m, web, seed, n=20):
        self.sense = Sensors(m, web["stand"])
        self.m = m
        self.pool = web["reset"]
        self.rng = np.random.default_rng(seed)
        self.ds = [mj.MjData(m) for _ in range(n)]
        self.age = np.zeros(n, int)
        self.role = np.resize(STARTS, n)
        self.count = np.zeros(5, int)
        self.goal, self.peak, self.rise, self.hold = np.zeros((4, n))
        self.physical_steps = 0
        for i in range(n):
            self.reset(i)
        self.current = self.sense.read(self.ds)
        self.force = np.zeros(6)
        self.foot_map = {b: i // 2 for i, b in enumerate(self.sense.feet)}

    def reset(self, i):
        m, d = self.m, self.ds[i]
        slot = self.role[i]
        samples = self.pool[self.pool[:, 1] == slot]
        row = samples[self.rng.integers(len(samples))]
        self.goal[i], self.peak[i], self.rise[i] = row[[0, 2, 3]]
        self.hold[i] = self.age[i] = 0
        self.count[slot] += 1
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, np.r_[0.0, row[5:]], mj.mjtState.mjSTATE_FULLPHYSICS)
        d.ctrl[:] = d.act
        mj.mj_forward(m, d)

    def obs(self):
        return self.sense.obs(self.current, self.goal, self.peak, self.rise)

    def integrate(self, commands):
        m = self.m
        loads = np.zeros((len(self.ds), 5, 3))
        for i, d in enumerate(self.ds):
            d.ctrl[:] = commands[i]
            before = d.time
            for t in range(5):
                mj.mj_step(m, d)
                for j, c in enumerate(d.contact):
                    a, b = c.geom
                    if self.sense.floor not in (a, b):
                        continue
                    body = m.geom_bodyid[b if a == self.sense.floor else a]
                    k = self.foot_map.get(body, 2)
                    mj.mj_contactForce(m, d, j, self.force)
                    loads[i, t, k] += (1 if a == self.sense.floor else -1) * (
                        self.force[:3] @ c.frame.reshape(3, 3)
                    )[2]
            if any(w.number for w in d.warning) or abs(d.time - before - 0.01) > 1e-8:
                raise RuntimeError("invalid physical transition, stopping batch")
            mj.mj_forward(m, d)
        self.physical_steps += len(self.ds) * 5
        return loads

    def step(self, commands):
        loads = self.integrate(commands)
        cur = self.sense.read(self.ds)
        self.age += 1
        fail = (
            (loads[:, :, :2].min((1, 2)) <= 0)
            | (loads[:, :, 2].max(1) >= 1)
            | (np.linalg.norm(cur["foot"], axis=2).max(1) >= 30)
            | (abs(cur["xy"]).max(1) >= 30)
        )
        # Contact forces for the reward and labels are measured over the actual
        # transition. Current observations are computed before the next command.
        terms, self.peak, self.rise, self.hold = reward(
            self.current,
            cur | {"support": loads[:, :, :2].mean(1)},
            self.goal,
            self.peak,
            self.rise,
            self.hold,
            commands,
            self.current["last"],
            fail,
        )
        completed = (
            (self.peak >= self.goal) & (self.hold >= 50) & (self.rise >= 0.9) & ~fail
        )
        limit = self.age >= PERIOD
        done = fail | limit | completed
        outcome = self.sense.outcome(cur)
        support = loads[:, :, :2].min(1) > 0
        for i in np.flatnonzero(done):
            self.reset(i)
        self.current = self.sense.read(self.ds) if done.any() else cur
        return terms, done, outcome, support, fail, completed
