"""Knee coordinate reduction with MuJoCo inverse contact. Diagnostic only."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from impulse_audit import momentum
from native_report import save
from scipy.optimize import root
from trc_dynamic import Spine, run
from trc_rig import FRAMES, Rig


class ContactConvergenceError(ValueError):
    """The next geometric state has not passed the normal consistency check."""


def solve_geometry(surface, m, d, P, seed, refine, residual, checked, *, inner=None):
    # Fixed-point iteration can oscillate at a closest-feature switch.
    # Solve the same discrete-gradient equation jointly on the two
    # local charts. Never accept the optimizer status as a physics check.
    axes = [(i, j) for i, idx in enumerate(surface.axes) for j in idx]
    rows, cols = zip(*axes)
    initial = seed.copy()

    def update(normal):
        surface.J[rows, cols] = normal
        surface.linearize(m, d, P)
        # Keep the exact residual and unilateral acceptance checks. The
        # accelerated inner solve already falls back to the generic root.
        return checked(
            inner(initial) if inner is not None else root(residual, initial, tol=1e-10)
        )

    def defect(normal):
        current = update(normal)
        refine(m, d, P, current.x)
        return surface.J[rows, cols] - normal

    guess = surface.J[rows, cols].copy()
    # Keep trial normals local at a switch between closest features.
    # A distant trial can make the inner unilateral problem singular.
    if getattr(surface, "hard_contact", False):
        guess = surface.start[rows, cols].copy()
        weight = 0.6
        previous = None
        for it in range(250):
            sol = update(guess)
            if not refine(m, d, P, sol.x):
                return sol, it + 1
            diff = surface.J[rows, cols] - guess
            if previous is not None and diff @ previous < 0:
                weight = max(0.005, weight * 0.5)
            previous = diff
            guess += weight * diff
    outer = root(defect, guess, tol=1e-11, options={"factor": 0.02, "eps": 1e-12})
    sol = update(outer.x)
    if refine(m, d, P, sol.x):
        raise ContactConvergenceError("contact geometry did not converge")
    return sol, int(outer.nfev)


class Knee:
    def __init__(self, r, mode):
        m = r.m
        self.scratch = mj.MjData(m)
        self.surface = None
        self.test_push = None
        self.rescues = []
        self.geometry_retries = []
        self.equipment = getattr(r, "equipment", None)
        self.curves = []
        for n, (parent, curve) in r.ex.curves.items():
            if not n.startswith("knee_"):
                continue
            if (
                mode == "none"
                or mode == "pair"
                and not n.startswith("knee_angle_translation2_")
            ):
                continue
            j = m.joint(n)
            p = m.joint(parent)
            self.curves.append(
                (j.qposadr[0], j.dofadr[0], p.qposadr[0], p.dofadr[0], curve)
            )
        if mode == "trunk":
            from lumbar_limits import domain

            factors, motion, _ = domain(r.folder)
            for name, (parent, coeff) in motion.items():
                j = m.joint(name)
                p = m.joint(parent)
                curve = os.LinearFunction(coeff / factors[parent], 0.0)
                self.curves.append(
                    (j.qposadr[0], j.dofadr[0], p.qposadr[0], p.dofadr[0], curve)
                )
        if len(self.curves) != {"none": 0, "pair": 2, "knees": 14, "trunk": 26}[mode]:
            raise ValueError("layout")
        self.keep = np.delete(np.arange(m.nv), [x[1] for x in self.curves])
        self.P = np.eye(m.nv)[:, self.keep]
        self.ids = {v: i for i, v in enumerate(self.keep)}
        from high_knee import Tissue, model_id

        self.tissue = (
            Tissue(m, self.curves)
            if model_id() != "legacy" and mode == "knees"
            else None
        )
        self.rows = []
        self.last = np.zeros(len(self.keep))

    def chart(self, d):
        c = np.zeros(len(d.qvel))
        for q, i, x, j, f in self.curves:
            u = os.Vector(1, float(d.qpos[x]))
            g = f.calcDerivative([0], u)
            if (
                abs(d.qpos[q] - f.calcValue(u)) > 1e-10
                or abs(d.qvel[i] - g * d.qvel[j]) > 1e-10
            ):
                raise ValueError("chart")
            self.P[i, self.ids[j]] = g
            c[i] = (
                0.0 if isinstance(f, os.LinearFunction) else f.calcDerivative([0, 0], u)
            ) * d.qvel[j] ** 2
        return c

    def step(self, m, d):
        h = m.opt.timestep
        # Only the paired evaluation fixture supplies an explicit horizontal push.
        push = None
        if self.test_push is not None:
            push = self.test_push.apply(m, d, len(self.rows))
        surface = self.surface
        active = surface is not None and surface.add(m, d)
        if self.tissue is not None:
            d.qfrc_applied[:] += self.tissue.apply(m, d, True)
        c = self.chart(d)
        P = self.P
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        A = P.T @ M @ P
        b = P.T @ (M @ c + d.qfrc_bias - d.qfrc_passive - d.qfrc_applied)
        J = np.empty((d.nefc, m.nv))
        if mj.mj_isSparse(m):
            mj.mju_sparse2dense(
                J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind
            )
        else:
            J[:] = d.efc_J.reshape(J.shape)
        B = J @ P
        offset = J @ c - d.efc_aref

        # Experimental implicit tissue uses the same damped step as integration.
        prepare = getattr(surface, "prepare_step", None)
        if prepare is not None:
            prepare(m, d, P, A)

        # If the stop Jacobian sees a damped velocity but MuJoCo contacts
        # see an undamped acceleration, the normal response can be negative.
        # Solve for the actual velocity increment per second in every row.
        coupled = getattr(surface, "hard_contact", False)
        if coupled:
            A = A + h * (P.T @ (m.dof_damping[:, None] * P))

        def residual(a):
            mj.mj_constraintUpdate(m, d, B @ a + offset, None, 0)
            r = A @ a + b - B.T @ d.efc_force
            if prepare is not None:
                r -= surface.reduced(a)
            return r

        def solve(warm):
            solver = getattr(self, "acceleration_solver", None)
            if solver is not None:
                from types import SimpleNamespace

                self.solver_calls = getattr(self, "solver_calls", 0) + 1
                if getattr(solver, "selective", False):
                    from dip_dynamics import direct

                    x = direct(A, b, B, offset, d, surface, warm)
                    if (
                        x is not None
                        and np.isfinite(x).all()
                        and np.max(np.abs(residual(x))) < 1e-9
                    ):
                        return SimpleNamespace(
                            x=x, nfev=1, message="direct residual checked"
                        )
                x = solver(A, b, B, offset, d, surface, warm)
                if (
                    getattr(self, "native_newton", False)
                    and x is not None
                    and np.max(np.abs(residual(x))) >= 1e-9
                ):
                    from dip_dynamics import native_correct

                    x = native_correct(m, d, A, b, B, offset, surface, x)
                if (
                    x is not None
                    and np.isfinite(x).all()
                    and np.max(np.abs(residual(x))) < 1e-9
                ):
                    return SimpleNamespace(
                        x=x, nfev=1, message="native residual checked"
                    )
                self.solver_fallbacks = getattr(self, "solver_fallbacks", 0) + 1
            return root(residual, warm, tol=1e-10)

        sol = solve(self.last)
        # Multiple active fingers can make unscaled finite differences stall.
        # Retry the same equation in mass-normalized coordinates. Keep every
        # acceptance test below in the original units, including native inverse.
        if max(abs(residual(sol.x))) > 1e-6:
            from scipy.optimize import minimize

            W = np.linalg.inv(np.linalg.cholesky(A).T)
            cost = np.zeros(1)

            def primal(y):
                a = W @ y
                mj.mj_constraintUpdate(m, d, B @ a + offset, cost, 0)
                return 0.5 * y @ y + b @ a + cost[0], W.T @ (
                    A @ a + b - B.T @ d.efc_force
                )

            warm = minimize(
                primal, np.linalg.solve(W, self.last), jac=True, method="BFGS"
            )
            sol = root(residual, W @ warm.x, tol=1e-10)
            sol.nfev += warm.nfev

        def checked(candidate):
            # Refining the contact normal changes the equation. The initial
            # fallback alone cannot protect subsequent solves. Whiten both
            # coordinates and residual, then retest in the original units.
            before = max(abs(residual(candidate.x)))
            if before <= 1e-6:
                return candidate
            T = np.linalg.inv(np.linalg.cholesky(A).T)
            alternate = root(
                lambda y: T.T @ residual(T @ y),
                np.linalg.solve(T, candidate.x),
                tol=1e-11,
                options={"diag": np.ones(len(A))},
            )
            alternate.x = T @ alternate.x
            alternate.nfev += candidate.nfev
            after = max(abs(residual(alternate.x)))
            if after < before:
                self.rescues.append((len(self.rows), float(before), float(after)))
                return alternate
            return candidate

        stops = getattr(self, "stops", None)

        if getattr(stops, "surface", None) is not None:
            from rib_elastic import K_N_M

            def tangent(x):
                mj.mj_constraintUpdate(m, d, B @ x + offset, None, 1)
                quadratic = d.efc_state == mj.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
                H = A + (B.T * (d.efc_D * quadratic)) @ B
                for contact in d.contact:
                    start = contact.efc_address
                    if (
                        start >= 0
                        and d.efc_state[start]
                        == mj.mjtConstraintState.mjCNSTRSTATE_CONE
                    ):
                        dim = contact.dim
                        block = B[start : start + dim]
                        H += block.T @ contact.H[: dim * dim].reshape(dim, dim) @ block
                active = surface.y > surface.L @ x
                return H + K_N_M * surface.G[active].T @ surface.L[active]

            stops.tangent = tangent

        def constrained(candidate):
            candidate = checked(candidate)
            return (
                candidate
                if stops is None
                else stops.solve(m, d, A, P, candidate, residual)
            )

        sol = constrained(sol)
        refine = getattr(surface, "refine", None)
        if refine is not None:
            for _ in range(12):
                if not refine(m, d, P, sol.x):
                    break
                sol = constrained(solve(sol.x))
            else:
                sol, count = solve_geometry(
                    surface,
                    m,
                    d,
                    P,
                    sol.x,
                    refine,
                    residual,
                    constrained,
                    inner=solve if getattr(self, "fast_geometry", False) else None,
                )
                self.geometry_retries.append((len(self.rows), count))
        self.last = sol.x
        stop_force = 0 if stops is None else stops.force
        err = max(abs(residual(sol.x) - (0 if stops is None else P.T @ stop_force)))
        d.qacc[:] = P @ sol.x + c
        if prepare is not None:
            surface.apply(d, sol.x)
        if coupled:
            # Native passive force already includes damping at v_n. Account
            # for the remaining implicit increment once in the inverse audit.
            d.qfrc_applied[:] -= h * m.dof_damping * (P @ sol.x)
        # Independently re-evaluate native inverse, including all velocity terms.
        forces = d.efc_force.copy()
        if active:
            # mj_inverse would erase the additional narrow-phase contacts.
            mj.mj_fwdPosition(m, d)
            mj.mj_fwdVelocity(m, d)
            if surface.add(m, d) != active:
                raise ValueError("narrow phase replay")
            mj.mj_inverseSkip(m, d, mj.mjtStage.mjSTAGE_VEL, 1)
            surface.measure(m, d, active)
        else:
            mj.mj_inverse(m, d)
        reaction = d.qfrc_inverse - d.qfrc_applied - stop_force
        projected = max(abs(P.T @ reaction))
        power = abs(d.qvel @ reaction)
        if (
            not np.isfinite([err, projected, power]).all()
            or max(err, projected, power) > 1e-6
            or max(abs(forces - d.efc_force)) > 1e-6
        ):
            raise ValueError(
                (sol.message, err, projected, power, max(abs(forces - d.efc_force)))
            )
        p0, _ = momentum(m, d)
        ground = np.zeros(3)
        floor = m.geom("floor").id
        for j, contact in enumerate(d.contact):
            if floor not in contact.geom or contact.efc_address < 0:
                continue
            local = np.empty(6)
            mj.mj_contactForce(m, d, j, local)
            ground += (1 if contact.geom1 == floor else -1) * (
                local[:3] @ contact.frame.reshape(3, 3)
            )
        if self.equipment:
            ground += self.equipment.human_force(m, d, h)
        if push is not None:
            ground += push
        impulse = h * (ground + m.opt.gravity * m.body_subtreemass[1])
        # Advance only independent velocities and coordinates; expand for kinematics.
        u = d.qvel[self.keep].copy()
        damping = P.T @ (m.dof_damping[:, None] * P)
        du = sol.x if coupled else np.linalg.solve(A + h * damping, A @ sol.x)
        u += h * du
        v = np.zeros(m.nv)
        v[self.keep] = u
        if stops is not None:
            stops.audit(m, d, v)
        if prepare is not None:
            surface.check_step(m, v)
        mj.mj_integratePos(m, d.qpos, v, h)
        d.qvel[:] = v
        for q, i, x, j, f in self.curves:
            arg = os.Vector(1, float(d.qpos[x]))
            d.qpos[q] = f.calcValue(arg)
            d.qvel[i] = f.calcDerivative([0], arg) * v[j]
        d.time += h
        if self.equipment:
            self.equipment.after(m, d, h)
        z = self.scratch
        z.qpos[:] = d.qpos
        z.qvel[:] = d.qvel
        mj.mj_kinematics(m, z)
        mj.mj_comPos(m, z)
        mj.mj_comVel(m, z)
        p1, _ = momentum(m, z)
        self.rows.append(
            [err, projected, power, max(abs(c)), sol.nfev, *list(p1 - p0 - impulse)]
        )


def bench(r, folder, mode, ms, duration, count):
    m = r.m
    orig = r.orig
    r.read(FRAMES[0])
    spine = Spine(r)
    for f in FRAMES[:count]:
        m.eq_data[:] = orig
        engine = Knee(r, mode)
        for row in run(r, spine, folder, f, ms, duration, integrator=engine):
            row.update(
                zip(
                    [
                        "residual",
                        "inverse",
                        "power",
                        "curvature",
                        "evals",
                        "dx_Ns",
                        "dy_Ns",
                        "dz_Ns",
                    ],
                    engine.rows[-1],
                    strict=True,
                )
            )
            yield row
        print(mode, row, flush=True)


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    duration, count = map(int, sys.argv[6:8])
    r = Rig(folder, lib, source, thumb=True)
    r.orig = r.m.eq_data.copy()
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    for key in sys.argv[8:]:
        mode, value = key.split("_")
        save(dest, key, list(bench(r, path, mode, float(value), duration, count)))
