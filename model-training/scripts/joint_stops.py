"""Unilateral end stops in independent coordinates, solved with contact forces."""

import mujoco as mj
import numpy as np
from scipy.optimize import root


class EndStops:
    def __init__(self, m, keep):
        self.keep = keep
        j = m.dof_jntid[keep]
        self.ids = np.flatnonzero(
            m.jnt_limited[j] & (m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE)
        )
        self.joints = j[self.ids]
        self.q = m.jnt_qposadr[self.joints]
        self.bounds = m.jnt_range[self.joints].copy()
        self.events = []
        self.force = np.zeros(m.nv)

    def solve(self, m, d, A, P, sol, residual):
        h = m.opt.timestep
        self.force.fill(0)
        H = A + h * (P.T @ (m.dof_damping[:, None] * P))
        v = d.qvel[self.keep][self.ids]
        q = d.qpos[self.q]
        goal = (self.bounds - q[:, None] - h * v[:, None]) / (h * h)
        advance = np.linalg.solve(H, A @ sol.x)[self.ids]
        active = {}
        W = {}
        for _ in range(32):
            low = goal[:, 0] - advance
            high = advance - goal[:, 1]
            violation = np.maximum(low, high)
            i = np.argmax(violation)
            if violation[i] * h * h > 1e-12:
                if i in active:
                    raise ValueError("inconsistent stop")
                active[i] = int(high[i] > low[i])
            elif not active:
                return sol
            else:
                break
            while True:
                rows = list(active)
                ids = self.ids[rows]
                for r, j in zip(rows, ids, strict=True):
                    if r not in W:
                        W[r] = np.linalg.solve(H.T, np.eye(len(A))[j]) @ A
                C = np.stack([W[r] for r in rows])
                target = goal[rows, list(active.values())]

                def equation(a, C=C, target=target, ids=ids):
                    f = residual(a)
                    f[ids] = (C @ a - target) * A.diagonal()[ids]
                    return f

                new = root(equation, sol.x, tol=1e-11)
                if not np.isfinite(new.x).all() or max(abs(equation(new.x))) > 1e-6:
                    raise ValueError("stop residual")
                f = residual(new.x)[ids]
                wrong = f * (2 * np.array(list(active.values())) - 1)
                if max(wrong) <= 1e-10:
                    sol = new
                    advance = np.linalg.solve(H, A @ sol.x)[self.ids]
                    self.force.fill(0)
                    self.force[self.keep[ids]] = f
                    break
                del active[rows[np.argmax(wrong)]]
                if not active:
                    raise ValueError("inconsistent stop direction")
        else:
            raise ValueError("stop active set did not converge")
        return sol

    def audit(self, m, d, v):
        for i in np.flatnonzero(self.force):
            j = m.dof_jntid[i]
            work = m.opt.timestep * v[i] * self.force[i]
            if work > 1e-9:
                raise ValueError("positive stop work")
            self.events.append(
                (d.time, m.joint(j).name, float(self.force[i]), float(work))
            )
