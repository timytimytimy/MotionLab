"""Audit every solved interval, including the final unstepped boundary."""

import mujoco as mj
import numpy as np
from lumbar_limits import domain
from support_clock import Clock


class SquatClock(Clock):
    def __init__(self, folder):
        super().__init__()
        self.f, self.dep, self.bounds = domain(folder)
        self.reason = None
        self.full_domain = False
        self.rib_gap = None
        self.completed_poses = ()
        self.clear()

    def clear(self):
        self.margin = np.inf
        self.residual = 0.0
        self.stop_rows = 0
        self.pending_poses = []
        self.depth = np.full(2, np.inf)

    def invalid(self, m, d, k):
        if k != self.steps or self.pending:
            raise RuntimeError("invalid boundary")
        if not np.isfinite(np.r_[d.qpos, d.qvel]).all() or np.any(d.warning.number):
            self.reason = "solver"
            return True
        if self.full_domain:
            from trc_ranges import violations

            bad = [n for n, *_ in violations(m, d.qpos)]
            if bad:
                self.reason = "joint_range " + " ".join(bad)
                return True
        if self.rib_gap is not None:
            self.gaps = self.rib_gap(d.qpos)
            bad = [
                s
                for s, g in zip("lr", self.gaps, strict=True)
                if not (np.isfinite(g) and g > 0)
            ]
            if bad:
                self.reason = "scapula_rib " + " ".join(bad)
                return True
        q = {n: d.joint(n).qpos[0] / a for n, a in self.f.items()}
        for n, a in q.items():
            lo, hi = self.bounds[n]
            self.margin = min(self.margin, a - lo, hi - a)
            if not lo <= a <= hi:
                self.reason = "lumbar_domain"
        for n, (master, scale) in self.dep.items():
            self.residual = max(
                self.residual, abs(d.joint(n).qpos[0] - q[master] * scale)
            )
        if k:
            self.pending_poses.append((k, tuple(map(float, d.qpos))))
        if k and self.n and not k % self.n:
            if len(self.pending_poses) != self.n:
                raise RuntimeError("pose clock")
            self.completed_poses = tuple(self.pending_poses)
            self.last = {
                "lumbar_margin_rad": float(self.margin),
                "lumbar_coupling_rad": float(self.residual),
                "lumbar_stops": self.stop_rows,
                "center_depth_m": tuple(map(float, self.depth)),
                "root_z_m": float(d.qpos[2]),
            }
            self.clear()
            # Retain this endpoint as the next window's initial state.
            for n, a in q.items():
                lo, hi = self.bounds[n]
                self.margin = min(self.margin, a - lo, hi - a)
            for n, (master, scale) in self.dep.items():
                self.residual = max(
                    self.residual, abs(d.joint(n).qpos[0] - q[master] * scale)
                )
        return self.reason is not None

    def before(self, ex, d, t):
        super().before(ex, d, t)
        for i, s in enumerate("lr"):
            z = (
                d.joint("knee_angle_" + s).xanchor[2]
                - d.joint("hip_flexion_" + s).xanchor[2]
            )
            self.depth[i] = min(self.depth[i], z)

    def after(self, m, d, t):
        super().after(m, d, t)
        for j in d.efc_id[d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT]:
            n = m.joint(j).name
            if n in self.f or n in self.dep:
                self.stop_rows += 1
                self.reason = "lumbar_stop"

    def report(self, stop):
        if stop:
            return {"invalid_reason": self.reason}
        return (
            {"diagnostic": self.last.copy(), "poststep_qpos": self.completed_poses}
            if self.steps
            else {}
        )
