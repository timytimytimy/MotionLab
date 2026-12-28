"""Mass-weighted reach in a standing frame. Analysis never changes a rollout."""

import numpy as np

from motionlab.body.physics import mj, retarget


class SegmentBalance:
    """Split an upper-body horizontal moment about the hips into two lengths.

    Count arm motion about each shoulder separately from the movement of the
    shoulders with the torso. After division by body mass the two contributions
    sum to the horizontal displacement of whole-body COM due to the upper body
    relative to the hips. The lower-body moment and the translation of the hips
    are not included.
    """

    def __init__(self, m, stand):
        self.m = m
        self.data = mj.MjData(m)
        self.upper = m.body("lumbar5").id
        self.arms = [m.body("humerus_" + side).id for side in "rl"]
        self.hips = [m.body("femur_" + side).id for side in "rl"]
        for a in self.arms:
            b = a
            while b and b != self.upper:
                b = int(m.body_parentid[b])
            if not b:
                raise ValueError("Arm must be part of upper body")
        self.fraction = m.body_subtreemass * (1000.0 / m.body_subtreemass[1])
        self.project(stand)
        feet = self.data.xpos
        direction = sum(
            feet[m.body("toes_" + side).id, :2] - feet[m.body("calcn_" + side).id, :2]
            for side in "rl"
        )
        if np.linalg.norm(direction) < 1e-5:
            raise ValueError("Cannot infer the forward axis")
        self.axis = direction / np.linalg.norm(direction)
        self.origin = self.measure()

    def project(self, q):
        # Kinematics in private scratch memory only. No dynamics or control.
        self.data.qpos[:] = q[: self.m.nq]
        mj.mj_kinematics(self.m, self.data)
        mj.mj_comPos(self.m, self.data)

    def measure(self):
        d = self.data
        s = d.subtree_com[:, :2] @ self.axis
        p = d.xpos[:, :2] @ self.axis
        right, left = self.hips
        hip = 0.5 * (p[right] + p[left])
        upper = self.fraction[self.upper] * (s[self.upper] - hip)
        arms = sum(self.fraction[i] * (s[i] - p[i]) for i in self.arms)
        return np.array([arms, upper - arms, 1000 * d.subtree_com[1, 2]])

    def relative(self, states):
        x = np.asarray(states)
        if x.shape[-1] < self.m.nq:
            raise ValueError("Need complete configurations")
        flat = x.reshape(-1, x.shape[-1])
        out = np.empty((len(flat), 3))
        for i, v in enumerate(flat):
            self.project(v)
            out[i] = self.measure() - self.origin
        return out.reshape(*x.shape[:-1], 3)

    def profile(self, q, progress):
        relative = self.relative(q)
        z = relative[0, 2] - relative[:, 2]
        if z.max() <= 1:
            raise ValueError("No descending reference")
        idx = np.arange(int(z.argmax()) + 1)
        knots, pick = np.unique(z[idx] / z.max(), return_index=True)
        change = relative[pick, :2] - relative[0, :2]
        return np.stack([np.interp(progress, knots, y) for y in change.T], axis=-1)


class ReachObjective:
    """Web kinematics supply scores only. The actor receives no reference."""

    def __init__(self, m, stand, folder, goal, z, part):
        self.parts = {"arms": [0], "torso": [1], "both": [0, 1]}[part]
        self.measure = SegmentBalance(m, stand)
        q = retarget(m, folder, goal)["qpos"]
        self.target = self.measure.profile(q, np.clip(z / z.max(), 0, 1))
        self.scale = np.maximum(3.0, 0.15 * np.ptp(self.target, axis=0))

    def residual(self, states, ticks):
        change = self.measure.relative(states[ticks + 1])[:, :, :2]
        err = (change - self.target[ticks, None, :]) / self.scale
        return err[:, :, self.parts]
