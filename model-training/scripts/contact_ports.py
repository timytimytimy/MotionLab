"""World-frame wrench integrals at a fixed origin over one control interval."""

import mujoco as mj
import numpy as np


class Ports:
    def __init__(self, m, ports, origin=(0, 0, 0)):
        # Ordered (recipient geoms, counterpart geoms) pairs. Never mix support planes.
        self.m = m
        self.origin = np.array(origin, float)
        self.index = {}
        self.names = list(ports)
        if not ports or len(self.names) != len(set(self.names)):
            raise ValueError("ports")
        for i, (a, b) in enumerate(ports.values()):
            if (
                not a
                or not b
                or set(a) & set(b)
                or any(k < 0 or k >= m.ngeom for k in (*a, *b))
            ):
                raise ValueError("geometry")
            for x in a:
                for y in b:
                    if (x, y) in self.index:
                        raise ValueError("duplicate recipient")
                    self.index[x, y] = i
        self.reset()

    def reset(self):
        self.impulse = np.zeros((len(self.names), 6))
        self.peak = np.zeros(len(self.names))
        self.last = np.zeros_like(self.impulse)
        self.steps = 0
        self.last_time = None
        self.dt = self.m.opt.timestep

    def observe(self, d):
        h = self.dt
        if (
            d.model is not self.m
            or self.m.opt.timestep != h
            or (self.last_time is not None and abs(d.time - self.last_time - h) > 1e-10)
        ):
            raise ValueError("missing or duplicate substep")
        w = np.zeros_like(self.impulse)
        f = np.empty(6)
        for i, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a, b = c.geom
            ia = self.index.get((a, b))
            ib = self.index.get((b, a))
            if ia is None and ib is None:
                continue
            mj.mj_contactForce(self.m, d, i, f)
            force, moment = f.reshape(2, 3) @ c.frame.reshape(3, 3)
            z = np.r_[force, moment + np.cross(c.pos - self.origin, force)]
            if ia is not None:
                w[ia] -= z
            if ib is not None:
                w[ib] += z
        if not np.isfinite(w).all():
            raise ValueError("invalid contact")
        self.last_time = d.time
        self.steps += 1
        self.last = w
        self.impulse += h * w
        self.peak = np.maximum(self.peak, np.linalg.norm(w[:, :3], axis=1))

    def result(self, steps):
        if not steps or self.steps != steps:
            raise ValueError("incomplete interval")
        return self.impulse.copy(), self.impulse / (steps * self.dt), self.peak.copy()


def cop(w, min_load, origin=(0, 0, 0)):
    # Plane parallel to XY through the chosen wrench origin.
    if min_load <= 0 or not np.isfinite(min_load):
        raise ValueError("load threshold")
    if not np.isfinite(w).all():
        raise ValueError("nonfinite")
    if w[2] < min_load:
        return None
    return np.array(origin[:2]) + np.array([-w[4], w[3]]) / w[2]
