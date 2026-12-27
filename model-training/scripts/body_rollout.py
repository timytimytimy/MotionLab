"""Short floating-body CPU rollouts with eliminated joints, contact and stateful fibers."""

import json
import sys
from pathlib import Path

import clarabel as cl
import mujoco as mj
import numpy as np
import scipy.sparse as sp
from joint_audit import limits
from reduced_body import Case, Exact, Routes, arms, evaluate, install
from standing_cpu import fit


def cone_step(H, b, D, gap, cones):
    settings = cl.DefaultSettings()
    settings.verbose = False
    sol = cl.DefaultSolver(
        sp.csc_matrix(np.triu(H)), -b, sp.csc_matrix(-D), gap, cones, settings
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(str(sol.status))
    return np.array(sol.x), np.array(sol.z)


class Body:
    def __init__(self, folder, lib, free=False):
        self.folder = folder
        self.ex = ex = Exact(folder, free_shoulders=free)
        m = self.m = ex.m
        domains, _ = limits(m, folder)
        self.ranges = np.array(
            [
                ex.source_ranges[n]
                if n.startswith(("knee_angle", "flexion_", "deviation_"))
                else domains[m.joint(n).id][0]
                for n in ex.names
            ]
        )
        d, _ = fit(m)
        self.initial = {n: d.joint(n).qpos[0] for n in ex.names}
        self.root = d.qpos[:7].copy()
        import os

        if os.getenv("MOTIONLAB_KNEE_2023"):
            from high_knee import athlete_axes, athlete_rom
            from high_knee import install as install_knee

            install_knee(ex, os.environ["MOTIONLAB_KNEE_2023"])
            axes = ("knee_angle", *athlete_axes()) if athlete_rom() else ("knee_angle",)
            for side in "rl":
                for axis in axes:
                    n = axis + "_" + side
                    ex.source_ranges[n] = m.joint(n).range.copy()
                    self.ranges[ex.names.index(n)] = ex.source_ranges[n]
        install(ex)
        self.routes = Routes(m, folder / "mob7.osim")
        if os.getenv("MOTIONLAB_KNEE_2023"):
            from high_knee import Paths

            self.routes.knee = Paths(ex)
        self.case = Case(folder, lib)
        self.ids = [m.actuator(n).id for n in self.case.names]
        if hasattr(ex, "web_ratio"):
            from web_body import fibers

            fibers(self.case, ex.web_ratio[self.ids])
        self.activation = d.act[m.actuator_actadr[self.ids]].copy()
        if self.activation.min() < -1e-12 or self.activation.max() > 1 + 1e-12:
            raise ValueError("invalid bounded solution")
        self.activation = np.clip(self.activation, 0.0, 1.0)  # BVLS roundoff at bounds
        self.free = free
        self.calibrated = None

    def equilibrate(self, L, a):
        if getattr(self, "fiber_start", "legacy") == "static":
            from fiber_fixedpoint import stationary

            return stationary(self.case, L, a)
        state = self.case.t["lopt"].copy()
        for _ in range(250):
            state, F, _ = self.case.step(L, state, a, 0.001)
        return state, F

    def support_target(self, d, P):
        # Independent muscle force bounds and zero net root acceleration at the standing pose.
        from scipy.optimize import linprog

        m = self.m
        d0 = mj.MjData(m)
        d0.qpos[:] = d.qpos
        d0.qpos[2] = self.root[2]
        mj.mj_forward(m, d0)
        blocks = []
        for c in d0.contact:
            if m.geom("floor").id not in c.geom:
                continue
            J = np.zeros((3, m.nv))
            b = max(m.geom_bodyid[c.geom])
            mj.mj_jac(m, d0, J, None, c.pos, int(b))
            blocks.append(J[2] @ P)
        support = np.array(blocks).T
        rhs = P.T @ (d.qfrc_bias - d.qfrc_passive)
        # Feasibility followed by minimum norm distributes normal forces without artificial springs.
        primary = linprog(
            np.zeros(len(blocks)),
            A_eq=support[:6],
            b_eq=rhs[:6],
            bounds=(0, None),
            method="highs",
        )
        if not primary.success:
            raise RuntimeError("COM outside contact hull")
        from scipy.optimize import minimize

        rows = [2, 3, 4]
        sol = minimize(
            lambda x: x @ x,
            primary.x,
            jac=lambda x: 2 * x,
            bounds=[(0, None)] * len(blocks),
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda x: support[rows] @ x - rhs[rows],
                    "jac": lambda x: support[rows],
                }
            ],
        )
        if max(abs(support[:6] @ sol.x - rhs[:6])) > 1e-5:
            raise ValueError("unbalanced contact")
        if hasattr(self, "support_audit"):
            if np.any(d.qvel):
                raise ValueError("not static")
            self.support_audit(
                d0, P, support, sol.x, P.T @ d.qfrc_bias, P.T @ d.qfrc_passive
            )
        return rhs - support @ sol.x

    def recruit(self, d, R, L, P):
        from scipy.optimize import lsq_linear

        target = self.support_target(d, P)
        _, low = self.equilibrate(L, 0.0)
        _, high = self.equilibrate(L, 1.0)
        force_map = R.T * (high - low)
        a = lsq_linear(
            force_map[6:],
            (target - R.T @ low)[6:],
            method="bvls",
            bounds=(0.0, 1.0),
            max_iter=1000,
        )
        if not a.success:
            raise ValueError("recruitment")
        wanted = low + a.x * (high - low)
        lower = np.zeros(416)
        u = np.ones(416)
        for _ in range(14):
            mid = (lower + u) / 2
            _, F = self.equilibrate(L, mid)
            mask = F < wanted
            lower[mask] = mid[mask]
            u[~mask] = mid[~mask]
        act = (lower + u) / 2
        _, F = self.equilibrate(L, act)
        _, seed = self.equilibrate(L, self.activation)
        return act, {
            "seed_error": np.linalg.norm(target - R.T @ seed),
            "new_error": np.linalg.norm(target - R.T @ F),
            "negative_gain": int(np.sum(high < low - 1e-6)),
            "root_error": max(abs(target[:6])),
        }

    def policy(self, d, R, L):
        # Linearize actual elastic fiber equilibrium, reusing CPU standing controller gains.
        from lumbar_chart import chart
        from mechanics import TRUNK
        from muscle_qp import allocate

        act = self.calibrated[0]
        lo = np.maximum(act - 0.0001, 0.0)
        hi = np.minimum(act + 0.0001, 1.0)
        slope = (self.equilibrate(L, hi)[1] - self.equilibrate(L, lo)[1]) / (hi - lo)
        names = (
            TRUNK[:3]
            + [
                n + "_" + s
                for s in "rl"
                for n in (
                    "hip_flexion",
                    "hip_adduction",
                    "hip_rotation",
                    "knee_angle",
                    "ankle_angle",
                    "subtalar_angle",
                )
            ]
            + TRUNK[3:6]
        )
        cols = np.array([self.ex.names.index(n) for n in names])
        factors = chart(self.folder)[0]
        scale = np.ones(len(cols))
        scale[:3] = [factors[n] for n in TRUNK[:3]]
        gain = (R[:, 6 + cols].T * slope) * scale[:, None]
        weights = np.r_[
            600, 500, 200, np.tile([500, 380, 180, 420, 300, 90], 2), 600, 500, 200
        ]
        ankles = [names.index("ankle_angle_" + s) for s in "rl"]
        subtalar = [names.index("subtalar_angle_" + s) for s in "rl"]
        start = self.q.copy()
        com = d.subtree_com[1].copy()

        def feedback(d, u):
            mj.mj_subtreeVel(self.m, d)
            dx = d.subtree_com[1] - com
            vel = d.subtree_linvel[1]
            y = (
                0.85
                * weights
                * ((start[cols] - self.q[cols]) - 0.04 * u[6 + cols])
                / scale
            )
            y[ankles] -= 2700 * dx[0] + 560 * vel[0]
            y[subtalar] += np.array([-800.0, 800.0]) * (dx[1] + 0.3 * vel[1])
            return allocate(gain, gain @ act + y, act)

        return feedback

    def contacts(self, d, P, u, h, ground):
        m = self.m
        E = np.eye(len(u))[6:]
        matrices = [E, -E]
        gaps = [(self.q - self.ranges[:, 0]) / h, (self.ranges[:, 1] - self.q) / h]
        cones = [cl.NonnegativeConeT(2 * len(E))]
        foot = []
        for con in d.contact:
            bodies = m.geom_bodyid[con.geom]
            support = 0 in bodies
            if support and not ground:
                continue
            J, K = np.empty((2, 3, m.nv))
            for i, A in enumerate([J, K]):
                mj.mj_jac(m, d, A, None, con.pos, int(bodies[i]))
            frame = con.frame.reshape(3, 3)
            block = frame @ (K - J) @ P
            block[1:] *= con.friction[:2, None]
            matrices.append(block)
            gaps.append([con.dist / h, 0.0, 0.0])
            cones.append(cl.SecondOrderConeT(3))
            foot.append(support)
        return np.vstack(matrices), np.concatenate(gaps), cones, np.array(foot, bool)

    def run(
        self,
        ms,
        ground,
        push,
        steps_ms=100,
        record=None,
        activation_mode="seed",
        *,
        audit=None,
        push_sign=1,
        contact_solver=None,
    ):
        m = self.m
        ex = self.ex
        d = mj.MjData(m)
        h = m.opt.timestep = ms * 0.001
        self.q = np.array(list(self.initial.values()))
        d.qpos[:7] = self.root
        ex.forward(d, self.initial)
        floor = m.geom("floor").id
        d.qpos[2] -= min(c.dist for c in d.contact if floor in c.geom)
        u = np.zeros(len(self.q) + 6)
        act = self.activation.copy() if activation_mode == "seed" else np.zeros(416)
        z0 = d.qpos[2]
        state = self.case.t["lopt"].copy()
        trace = []
        calibration = {}
        worst = 0.0
        peak_power = 0.0
        min_gap = 0.0
        max_defect = 0.0
        max_force = 0.0
        top = ""
        for k in range(round(steps_ms / ms) + 1):
            t = k * ms
            P, c, M = evaluate(ex, d, dict(zip(ex.names, self.q)), u)
            self.routes.apply(m, d)
            R = arms(m, d, P)[self.ids]
            L = d.actuator_length[self.ids].copy()
            if k == 0:
                if activation_mode in ("recruited", "vary", "feedback"):
                    if self.calibrated is None:
                        self.calibrated = self.recruit(d, R, L, P)
                    act, calibration = self.calibrated
                    act = act.copy()
                state, F = self.equilibrate(L, act)
            if activation_mode == "feedback":
                if k == 0:
                    feedback = self.policy(d, R, L)
                if t % 10 == 0:
                    cmd = feedback(d, u)
                act += h * np.array(
                    [
                        mj.mju_muscleDynamics(x, y, m.actuator_dynprm[j, :3])
                        for j, x, y in zip(self.ids, cmd, act)
                    ]
                )
            if activation_mode == "vary":
                # Independent fixed excitations from static allocation, starting with original activations.
                if k == 0:
                    act = self.activation.copy()
                    state, F = self.equilibrate(L, act)
                cmd = self.calibrated[0]
                act += h * np.array(
                    [
                        mj.mju_muscleDynamics(x, y, m.actuator_dynprm[j, :3])
                        for j, x, y in zip(self.ids, cmd, act)
                    ]
                )
            force = np.zeros(m.nv)
            if push and 20 <= t < 40:
                b = m.body("torso").id
                mj.mj_applyFT(
                    m,
                    d,
                    [100.0 * push_sign, 0.0, 0.0],
                    np.zeros(3),
                    d.xipos[b],
                    b,
                    force,
                )
            B = P.T @ (force + d.qfrc_passive - d.qfrc_bias - M @ c)
            H = P.T @ M @ P
            damping = P.T @ (m.dof_damping[:, None] * P)
            D, gap, cones, foot = self.contacts(d, P, u, h, ground)
            if ground:
                min_gap = min(
                    min_gap,
                    min((x.dist for x in d.contact if floor in x.geom), default=0),
                )
            # Linearize the implicit tendon force about the old velocity.
            pred = L - h * (R @ u)
            _, F, _ = self.case.step(pred, state, act, h)
            eps = 1e-7
            delta = (
                self.case.step(pred + eps, state, act, h)[1]
                - self.case.step(pred - eps, state, act, h)[1]
            ) / (2 * eps)
            K = h * damping + h * h * (R.T @ (delta[:, None] * R))
            solver = cone_step if contact_solver is None else contact_solver
            v, z = solver(H + K, (H + K) @ u + h * (B + R.T @ F), D, gap, cones)
            new_state, F, _ = self.case.step(L - h * (R @ v), state, act, h)
            defect = H @ (v - u) - h * (B + R.T @ F - damping @ (v - u)) - D.T @ z
            max_defect = max(max_defect, max(abs(defect)))
            peak_power = max(
                peak_power, abs(u @ (R.T @ F) + F @ d.actuator_velocity[self.ids])
            )
            if max(abs(F)) > max_force:
                max_force = max(abs(F))
                top = self.case.names[int(np.argmax(abs(F)))]
            normal = z[2 * len(self.q) :: 3][foot].sum() / h
            if record:
                record(m, d, t, normal)
            if t % 5 == 0:
                trace.append(
                    [
                        t,
                        (d.qpos[2] - z0) * 1000,
                        normal,
                        np.degrees(d.joint("T12_L1_FE").qpos[0]),
                        np.linalg.norm(u[:3]),
                        np.degrees(d.joint("acromioclavicular_r1_r").qpos[0]),
                    ]
                )
            stop = abs(d.qpos[2] - z0) > 0.15
            if audit is not None:
                audit(
                    self,
                    d,
                    t,
                    h,
                    P,
                    H,
                    u,
                    v,
                    D,
                    z,
                    R.T @ F,
                    P.T @ force,
                    damping,
                    stop or k == round(steps_ms / ms),
                )
            if stop:
                break
            if not np.isfinite(v).all():
                raise ValueError("nonfinite")
            if k == round(steps_ms / ms):
                break
            mj.mj_integratePos(m, d.qpos, P @ v, h)
            state = new_state
            u = v
            self.q += h * u[6:]
            worst = max(
                worst, max(self.q - self.ranges[:, 1]), max(self.ranges[:, 0] - self.q)
            )
        return dict(
            **calibration,
            duration_ms=t,
            free=self.free,
            ground=ground,
            push=push,
            ms=ms,
            activation=activation_mode,
            limit=worst,
            min_gap_mm=1000 * min_gap,
            power_error_W=peak_power,
            peak_impulse_defect=max_defect,
            max_force=max_force,
            top=top,
            trace=trace,
        )


if __name__ == "__main__":
    body = Body(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "free")
    if "hold" in sys.argv:
        for push in (False, True):
            print(
                json.dumps(
                    body.run(
                        1,
                        True,
                        push,
                        steps_ms=2000,
                        activation_mode="feedback"
                        if "feedback" in sys.argv
                        else "recruited",
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
        sys.exit()
    if "recruit" in sys.argv:
        for ms in (1, 0.5, 0.25):
            for mode, push in [
                ("recruited", False),
                ("recruited", True),
                ("vary", False),
            ]:
                print(
                    json.dumps(
                        body.run(ms, True, push, activation_mode=mode), allow_nan=False
                    ),
                    flush=True,
                )
        sys.exit()
    for ms in (1, 0.5, 0.25):
        for ground, push, mode in [
            (True, False, "seed"),
            (False, False, "seed"),
            (True, True, "seed"),
            (True, False, "passive"),
        ]:
            print(
                json.dumps(
                    body.run(ms, ground, push, activation_mode=mode), allow_nan=False
                ),
                flush=True,
            )
