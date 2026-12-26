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
        self.audit_steps = 0
        self.high_water = np.full(len(self.q), -np.inf)
        self.force = np.zeros(m.nv)

    def foot_report(self, m):
        if not self.audit_steps:
            raise ValueError("No audited substeps")
        result = {}
        for i, j in enumerate(self.joints):
            name = m.joint(j).name
            if name.startswith(
                (
                    "ankle_angle_",
                    "subtalar_angle_",
                    "mtp_angle_",
                    "knee_angle_",
                    "hip_flexion_",
                )
            ):
                result[name] = {
                    "peak_deg": float(np.degrees(self.high_water[i])),
                    "upper_deg": float(np.degrees(self.bounds[i, 1])),
                    "stop_rows": sum(e[1] == name for e in self.events),
                }
        return {"substeps": self.audit_steps, "joints": result}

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
        # Hinge integration uses the post-solve velocity below, including the last substep.
        self.audit_steps += 1
        np.maximum(
            self.high_water,
            d.qpos[self.q] + m.opt.timestep * v[self.keep[self.ids]],
            out=self.high_water,
        )
        for i in np.flatnonzero(self.force):
            j = m.dof_jntid[i]
            work = m.opt.timestep * v[i] * self.force[i]
            if work > 1e-9:
                raise ValueError("positive stop work")
            self.events.append(
                (d.time, m.joint(j).name, float(self.force[i]), float(work))
            )


class ContactStops(EndStops):
    """Simultaneous Signorini solve for independent hinge and mesh normal rows."""

    clearance = 1e-6  # 1 micron positive numerical separation for unsigned distance

    def __init__(self, m, keep, surface):
        super().__init__(m, keep)
        self.surface = surface
        self.contacts = []
        self.normal = np.zeros(2)
        self.joint_force = self.force.copy()
        self.basis = np.eye(m.nv)[keep[self.ids]]

    def solve(self, m, d, A, P, sol, residual):
        h = m.opt.timestep
        s = self.surface
        q = d.qpos[self.q]
        g = np.r_[
            # Stay one numerical guard inside the bound. A roundoff crossing
            # would activate a second (soft) MuJoCo row for the same hard stop.
            np.maximum(q - self.bounds[:, 0] - 1e-10, 0),
            np.maximum(self.bounds[:, 1] - q - 1e-10, 0),
            np.maximum(s.gaps - self.clearance, 0),
        ]
        J = np.vstack([self.basis, -self.basis, s.J])
        rhs = -(g + h * (J @ d.qvel)) / (h * h)
        self.force.fill(0)
        self.normal.fill(0)
        self.joint_force.fill(0)
        active = []
        lam = np.empty(0)
        x = sol.x
        for iteration in range(40):
            violation = rhs - J @ (s.advance @ x)
            i = int(violation.argmax())
            if violation[i] * h * h <= 1e-12:
                if active:
                    self.force[:] = J[active].T @ lam
                    z = np.zeros(len(g))
                    z[active] = lam
                    self.normal[:] = z[-2:]
                    self.joint_force[:] = J[:-2].T @ z[:-2]
                sol.x = x
                return sol
            if i in active:
                raise ValueError("infeasible normal velocity")
            # Most finger/shoulder stops persist together. Seed the first
            # active set with all crossing rows, then pivot one row at a time.
            if not active and iteration == 0:
                active = np.flatnonzero(violation * h * h > 1e-12).tolist()
            else:
                active.append(i)
            while active:
                C = J[active] @ s.advance
                G = J[active] @ P
                b = rhs[active]
                n = len(A)

                def system(y, C=C, G=G, b=b, n=n):
                    return np.r_[residual(y[:n]) - G.T @ y[n:], C @ y[:n] - b]

                y = np.r_[x, np.zeros(len(active))]
                # Differentiate the actual friction cone and the tissue law.
                if hasattr(self, "tangent"):
                    for _it in range(12):
                        err = system(y)
                        if max(abs(err)) < 1e-9:
                            break
                        K = np.block(
                            [
                                [self.tangent(y[:n]), -G.T],
                                [C, np.zeros((len(b), len(b)))],
                            ]
                        )
                        step = np.linalg.solve(K, -err)
                        for j in range(9):
                            candidate = y + step * 2.0 ** (-j)
                            if np.linalg.norm(system(candidate)) < np.linalg.norm(err):
                                break
                        y = candidate
                if max(abs(system(y))) > 1e-7:
                    scale = 1 / np.sqrt(
                        np.r_[A.diagonal(), np.sum(C * C / A.diagonal(), axis=1)]
                    )

                    def scaled(z, scale=scale, system=system):
                        return scale * system(scale * z)

                    y = scale * root(scaled, y / scale, tol=1e-11).x
                if not np.isfinite(y).all() or max(abs(system(y))) > 1e-6:
                    raise ValueError(
                        (
                            "normal reaction residual",
                            d.time,
                            active,
                            max(abs(system(y))),
                            s.gaps,
                        )
                    )
                x, lam = y[:n], y[n:]
                if min(lam) >= -1e-10:
                    break
                active.pop(int(lam.argmin()))
            if not active:
                x = sol.x
        raise ValueError("normal active set failed")

    def audit(self, m, d, v):
        self.force, self.joint_force = self.joint_force, self.force
        try:
            super().audit(m, d, v)
        finally:
            self.force, self.joint_force = self.joint_force, self.force
        work = m.opt.timestep * self.normal * (self.surface.J @ v)
        if not np.isfinite(work).all() or max(work) > 1e-9:
            raise ValueError("positive normal work")
        if max(self.normal) > 0:
            self.contacts.append((d.time, *self.normal, *work))
