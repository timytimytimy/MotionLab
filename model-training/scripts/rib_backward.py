"""Backward Euler for the CPU145 compressive layer. Unchanged geometry and potential."""

import fcl
import mujoco as mj
import numpy as np
from rib_elastic import K_N_M, Elastic
from rib_native import CLEARANCE, RIB
from squat_env import SquatEnv


class Backward(Elastic):
    def __init__(self, gap):
        super().__init__(gap)
        self.predicted = []

    def add(self, m, d):
        if not np.array_equal(d.qpos, self.gap.d.qpos) or self.gap.m is not m:
            raise ValueError("stale surface")
        self.gaps = np.empty(2)
        self.J = np.zeros((2, m.nv))
        for i, side in enumerate(CLEARANCE):
            name = "scapula_" + side
            res = fcl.DistanceResult()
            g = fcl.distance(
                self.gap.objects[RIB],
                self.gap.objects[name],
                fcl.DistanceRequest(enable_nearest_points=True),
                res,
            )
            if not np.isfinite(g) or g <= 0:
                raise ValueError("gap")
            self.gaps[i] = g
            p, q = res.nearest_points
            v = (q - p) / g
            mj.mj_applyFT(m, d, -v, np.zeros(3), p, m.geom(RIB).bodyid[0], self.J[i])
            mj.mj_applyFT(m, d, v, np.zeros(3), q, m.geom(name).bodyid[0], self.J[i])
            if abs(np.linalg.norm(v) - 1) > 1e-9 or max(abs(self.J[i, :6])) > 1e-10:
                raise ValueError("internal force")
        return ()

    def prepare_step(self, m, d, P, A):
        h = m.opt.timestep
        self.speed = self.J @ d.qvel
        self.G = self.J @ P
        self.y = np.array(list(CLEARANCE.values())) - self.gaps - h * self.speed
        D = P.T @ (m.dof_damping[:, None] * P)
        self.L = h * h * np.linalg.solve((A + h * D).T, self.G.T).T @ A

    def force(self, a):
        return K_N_M * np.maximum(self.y - self.L @ a, 0.0)

    def reduced(self, a):
        return self.G.T @ self.force(a)

    def apply(self, d, a):
        f = self.force(a)
        self.history.append((self.gaps, f))
        for i, s in enumerate(CLEARANCE):
            if f[i] > 0:
                self.rows.append(
                    (d.time * 1000, s, self.gaps[i] * 1000, f[i], self.speed[i])
                )
        d.qfrc_applied[:] += self.J.T @ f

    def check_step(self, m, v):
        g, f = self.history[-1]
        dx = m.opt.timestep * (self.J @ v)
        self.predicted.append(dx)
        expected = K_N_M * np.maximum(np.array(list(CLEARANCE.values())) - g - dx, 0.0)
        if not np.isfinite(f).all() or max(abs(f - expected)) > 1e-8:
            raise ValueError("implicit normal")

    def work(self, last_mm):
        stats = super().work(last_mm)
        g, f = map(np.array, zip(*self.history, strict=True))
        actual = np.vstack([g, np.array(last_mm) * 0.001])
        linear = np.array(self.predicted)

        def energy(x):
            return (
                0.5
                * K_N_M
                * np.maximum(np.array(list(CLEARANCE.values())) - x, 0.0) ** 2
            )

        w = (f * linear).sum(1)
        pred = (energy(g + linear) - energy(g)).sum(1)
        actual_storage = np.diff(energy(actual), axis=0).sum(1)
        if np.max(w + pred) > 1e-10:
            raise ValueError("nonpassive tangent")
        return stats | {
            "tangent_work_J": float(w.sum()),
            "tangent_error_J": float((w + pred).sum()),
            "geometry_error_J": float((actual_storage - pred).sum()),
            "peak_balance_J": float(max(w + actual_storage)),
            "actual_balance_J": float((w + actual_storage).sum()),
        }


class BackwardTrial(SquatEnv):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.config = (*self.config, "cpu70-backward")

    def reset(self, **kw):
        obs = super().reset(**kw)
        self.surface = Backward(self.session.clock.rib_gap)
        self.session.live.knee.surface = self.surface
        return obs
