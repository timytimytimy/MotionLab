"""Unilateral conservative contrast only. No damping or tuned contact parameters."""

import fcl
import mujoco as mj
import numpy as np
from rib_native import CLEARANCE, RIB
from squat_env import SquatEnv

# Use the published DAS3 coefficient as a sensitivity value, not a human
# stiffness estimate. Replacing ellipsoid residuals by metric distance changes units of the gradient.
K_N_M = 20000.0


def potential(gap, margin):
    x = max(0.0, margin - gap)
    return 0.5 * K_N_M * x * x, K_N_M * x


class Elastic:
    def __init__(self, gap):
        self.gap = gap
        self.rows = []
        self.history = []

    def add(self, m, d):
        if self.gap.m is not m or not np.array_equal(d.qpos, self.gap.d.qpos):
            raise ValueError("stale surface")
        forces = np.zeros(m.nv)
        distances = []
        magnitudes = []
        for side, limit in CLEARANCE.items():
            blade = "scapula_" + side
            res = fcl.DistanceResult()
            g = fcl.distance(
                self.gap.objects[RIB],
                self.gap.objects[blade],
                fcl.DistanceRequest(enable_nearest_points=True),
                res,
            )
            if not np.isfinite(g) or g <= 0:
                raise ValueError("invalid gap")
            _, magnitude = potential(g, limit)
            distances.append(g)
            magnitudes.append(magnitude)
            if not magnitude:
                continue
            p, q = res.nearest_points
            v = (q - p) / g
            w = np.zeros(m.nv)
            mj.mj_applyFT(m, d, -v, np.zeros(3), p, m.geom(RIB).bodyid[0], w)
            mj.mj_applyFT(m, d, v, np.zeros(3), q, m.geom(blade).bodyid[0], w)
            if max(abs(w[:6])) > 1e-10 or abs(np.linalg.norm(v) - 1) > 1e-9:
                raise ValueError("internal reaction")
            self.rows.append((d.time * 1000, side, g * 1000, magnitude, w @ d.qvel))
            forces += w * magnitude
        self.history.append((distances, magnitudes))
        # Equal and opposite forces at the two witnesses. Only this isolated
        # comparison uses a soft potential in place of a native contact row.
        d.qfrc_applied[:] += forces
        return ()

    def work(self, last_mm):
        gaps, forces = map(np.array, zip(*self.history, strict=True))
        gaps = np.vstack([gaps, np.array(last_mm) * 0.001])
        V = 0.5 * K_N_M * np.maximum(np.array(list(CLEARANCE.values())) - gaps, 0) ** 2
        dx = np.diff(gaps, axis=0)
        W = float(np.sum(forces * dx))
        return {
            "gap_J": W,
            "delta_potential_J": float((V[-1] - V[0]).sum()),
            "defect_J": W + float((V[-1] - V[0]).sum()),
            "max_increment_m": float(abs(dx).max()),
        }


class ElasticTrial(SquatEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.config = (*self.config, "cpu70-elastic")

    def reset(self, **kwargs):
        out = super().reset(**kwargs)
        self.surface = Elastic(self.session.clock.rib_gap)
        self.session.live.knee.surface = self.surface
        return out
