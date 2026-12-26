"""Instrument the existing 438-channel dip. Only excitation commands change."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from dip_feedback import target
from muscle_qp import allocate
from rib_backward import BackwardTrial, DiscreteTrial
from stand_regulate import Controller


def capture(x, v, z, g):
    return x + v * np.sqrt(z / g)


def foot(d):
    return np.mean(
        [d.body(k + "_" + s).xpos for k in ("calcn", "toes") for s in "rl"], axis=0
    )


class Monitor:
    def __init__(self, e):
        self.e = e
        self.clock = e.session.clock
        self.original = e.session.live.knee.step
        self.rows = []
        self.first = {}
        self.floor = e.m.geom("floor").id
        self.mass = e.m.body_subtreemass[1]
        self.gravity = -e.m.opt.gravity[2]
        self.ground0 = foot(e.fk)[0]
        self.x0 = e.com[0]
        self.ankles = [e.m.joint("ankle_angle_" + s).dofadr[0] for s in "rl"]
        self.hips = [e.m.joint("hip_flexion_" + s).dofadr[0] for s in "rl"]
        self.last_cop = self.x0
        self.tau0 = None
        self.last_force = np.ones(2) * self.mass * self.gravity / 2

    def after(self, m, d):
        t = d.time * 1000
        self.original(m, d)
        # Contacts and kinematics at start of substep, with the solved reaction.
        w = np.zeros((2, 6))
        rear = np.zeros(2)
        lo = np.inf
        hi = -np.inf
        for j, c in enumerate(d.contact):
            if self.floor not in c.geom or c.efc_address < 0:
                continue
            g = c.geom2 if c.geom1 == self.floor else c.geom1
            name = m.body(m.geom_bodyid[g]).name
            if not name.startswith(("calcn_", "toes_")):
                raise ValueError("unexpected support")
            side = name[-1]
            i = "rl".index(side)
            f = np.empty(6)
            mj.mj_contactForce(m, d, j, f)
            F, T = (
                (1 if c.geom1 == self.floor else -1)
                * f.reshape(2, 3)
                @ c.frame.reshape(3, 3)
            )
            w[i, :3] += F
            w[i, 3:] += T + np.cross(c.pos, F)
            axis = d.body("calcn_" + side).xmat.reshape(3, 3)[:, 0]
            if axis @ (c.pos - d.joint("ankle_angle_" + side).xanchor) < 0:
                rear[i] += F[2]
            if F[2] > 0:
                lo = min(lo, c.pos[0])
                hi = max(hi, c.pos[0])
        if w[:, 2].sum() <= 0:
            raise ValueError("no ground force")
        front = w[:, 2] - rear
        for i, s in enumerate("rl"):
            if front[i] <= 1e-9:
                self.first.setdefault("no_fore_" + s, t)
            if rear[i] <= 1e-9:
                self.first.setdefault("no_rear_" + s, t)
        self.rows.append(
            [
                *w.sum(0),
                *rear,
                *front,
                *d.qfrc_applied[self.ankles],
                *d.qfrc_applied[self.hips],
                lo,
                hi,
            ]
        )

    def summarize(self, r, prev):
        e = self.e
        a = np.array(self.rows)
        self.rows.clear()
        if len(a) != round(0.01 / e.m.opt.timestep):
            raise ValueError("window")
        mean = a.mean(0)
        self.last_force = mean[6:8] + mean[8:10]
        x = e.com[0]
        v = e.vcom[0]
        self.last_cop = -mean[4] / mean[2]
        if self.tau0 is None:
            self.tau0 = mean[10:12].copy()
        err = self.mass * (v - prev) - 0.01 * mean[0]
        if abs(r["support_N"] - mean[2]) > 1e-7:
            raise ValueError("support")
        t = e.elapsed * 10
        xi = capture(x, v, e.com[2], self.gravity)
        for k, ok in (
            ("cp_behind", xi < mean[14]),
            ("com_behind", x < mean[14]),
            ("drift", abs(x - foot(e.fk)[0]) >= 0.1),
        ):
            if ok:
                self.first.setdefault(k, t)
        return [
            t,
            (e.z0 - e.com[2]) * 1e3,
            (x - self.ground0) * 1e3,
            v,
            (xi - self.ground0) * 1e3,
            (self.last_cop - self.ground0) * 1e3,
            (mean[14] - self.ground0) * 1e3,
            (mean[15] - self.ground0) * 1e3,
            mean[0],
            mean[2],
            *mean[6:14],
            err,
            r["momentum_error_Ns"],
            int(r["bottom"]),
            int(r["stable"]),
            np.degrees(r["knee"]),
            r["slip_m"] * 1000,
            max(u["torso_peak_rad_s"] for u in self.clock.rows[-2:]),
        ]


COLUMNS = [
    "ms",
    "drop_mm",
    "x_mm",
    "vx_m_s",
    "capture_mm",
    "cop_mm",
    "rear_edge_mm",
    "front_edge_mm",
    "fx_N",
    "fz_N",
    "rear_r_N",
    "rear_l_N",
    "front_r_N",
    "front_l_N",
    "ankle_r_Nm",
    "ankle_l_Nm",
    "hip_r_Nm",
    "hip_l_Nm",
    "err_x_Ns",
    "err_z_Ns",
    "bottom",
    "stable",
    "knee_deg",
    "slip_mm",
    "torso_rad_s",
]


def pivot(x, z, vx, vz, H, mass, g, fz, x0):
    """Equivalent pivot from sagittal momentum about the initial ground point."""
    angular = H + mass * (z * vx - (x - x0) * vz)
    omega = np.sqrt(g / z)
    return x0 + 2 * (mass * g * (x - x0) + omega * angular) / fz


class Balance:
    def __init__(self, e, m, c, mode):
        self.e, self.m, self.c, self.mode = e, m, c, mode
        self.j = [c.speed.index(k) for k in m.ankles]
        self.integral = np.zeros(2)
        self.pitch_lead = 0.04
        self.pitch_goal = 0.0
        self.pitch_rate = 0.0
        self.hips = [c.speed.index(k) for k in m.hips]
        self.spine = [
            e.session.cache["reset"][1].names.index(k)
            for k in ("flex_extension", "T12_L1_FE")
        ]
        self.initial = e.fk.body("torso").xmat.reshape(3, 3).copy()

    def action(self):
        c = self.c
        d = self.e.fk
        delta = (c.goal - d.qpos[c.position] - 0.04 * d.qvel[c.speed]) / c.span
        return self.allocate(delta)

    def allocate(self, delta):
        """Add the same balance feedback to a caller's normalized moment request."""
        e, m, c = self.e, self.m, self.c
        d = e.fk
        delta = delta.copy()
        xi = capture(e.com[0], e.vcom[0], e.com[2], m.gravity)
        desired = 2 * xi - m.x0
        if self.mode in (
            "momentum",
            "combined",
            "spine",
            "upright",
            "pivot",
            "elastic",
        ):
            desired = pivot(
                e.com[0],
                e.com[2],
                e.vcom[0],
                e.vcom[2],
                d.subtree_angmom[1, 1],
                m.mass,
                m.gravity,
                m.last_force.sum(),
                m.x0,
            )
        self.pivot_error = desired - m.last_cop
        if self.mode == "capture":
            delta[self.j] = -m.last_force * (desired - m.x0) / c.capacity[self.j]
        elif self.mode == "pressure":
            delta[self.j] -= m.last_force * (desired - m.last_cop) / c.capacity[self.j]
        elif self.mode in (
            "integral",
            "torso",
            "split",
            "momentum",
            "combined",
            "spine",
            "upright",
            "pivot",
            "elastic",
        ):
            error = -m.last_force * (desired - m.last_cop) / c.capacity[self.j]
            self.integral += error * (0.01 / 0.04)
            if self.mode in ("split", "pivot", "elastic"):
                delta[self.j] = 0
            delta[self.j] += self.integral + error
            if self.mode not in ("integral", "momentum"):
                J = np.zeros((3, e.m.nv))
                mj.mj_jacBody(e.m, d, None, J, e.m.body("torso").id)
                R = d.body("torso").xmat.reshape(3, 3) @ self.initial.T
                pitch = np.arctan2(R[0, 2], R[2, 2])
                self.current_pitch = pitch
                self.current_rate = J[1] @ d.qvel
                correction = (pitch - self.pitch_goal) + self.pitch_lead * (
                    J[1] @ d.qvel - self.pitch_rate
                )
                if self.mode != "spine":
                    delta[self.hips] -= correction / c.span[self.hips]
                if self.mode in ("spine", "upright", "pivot", "elastic"):
                    row = (J[1] @ c.mapping)[self.spine]
                    # Minimum normalized angular correction in the two independent spine axes.
                    y = row * c.span[self.spine]
                    delta[self.spine] -= y * correction / (y @ y)
        else:
            raise ValueError(self.mode)
        self.last_delta = delta
        if self.mode == "elastic":
            from body_rollout import arms
            from fiber_fixedpoint import stationary

            b, ex, *_ = e.session.cache["reset"]
            z = mj.MjData(e.m)
            z.qpos[:] = d.qpos
            B = ex.forward(z, {k: z.joint(k).qpos[0] for k in ex.names})
            b.routes.apply(e.m, z)
            R = arms(e.m, z, B)[b.ids][:, self.j].T
            L = z.actuator_length[b.ids]
            passive = stationary(b.case, L, np.zeros(416))[1]
            high = stationary(b.case, L, np.ones(416))[1]
            A = c.A.copy()
            A[self.j, :416] = R * (high - passive) / c.capacity[self.j, None]
            target = c.A @ c.base + delta
            # At fixed positions the same excitation can yield a different moment.
            target[self.j] = (
                delta[self.j]
                + (
                    (m.tau0 if m.tau0 is not None else np.zeros(2))
                    - R @ passive
                    - m.last_force * (desired - m.x0)
                )
                / c.capacity[self.j]
            )
            return allocate(A, target, c.base) - c.base
        return allocate(c.A, c.A @ c.base + delta, c.base) - c.base


def support_moment(e, q, mode, pitch=0.0):
    """Nominal sagittal demand, equal body weight per foot, no state writes."""
    m = e.m
    _, ex, ref, *_ = e.session.cache["reset"]
    d = mj.MjData(m)
    d.qpos[:] = ref.qpos
    if pitch:
        from scipy.spatial.transform import Rotation

        origin = Rotation.from_quat(ref.qpos[[4, 5, 6, 3]])
        d.qpos[3:7] = np.roll(
            (Rotation.from_rotvec([0, pitch, 0]) * origin).as_quat(), 1
        )
    B = ex.forward(d, dict(zip(ex.names, q, strict=True)))
    load = np.zeros(m.nv)
    for side in "rl":
        pt = d.body("calcn_" + side).xpos.copy()
        pt[0] = d.subtree_com[1, 0]
        pt[2] = 0
        mj.mj_applyFT(
            m,
            d,
            -m.body_subtreemass[1] * m.opt.gravity / 2,
            np.zeros(3),
            pt,
            m.body("calcn_" + side).id,
            load,
        )
    axes = ["knee_angle"]
    if mode in ("proximal", "leg"):
        axes.append("hip_flexion")
    if mode == "leg":
        axes.append("ankle_angle")
    rows = [ex.names.index(k + "_" + s) for k in axes for s in "rl"]
    return rows, (B.T @ (d.qfrc_bias - load))[rows]


def hip_terms(e, c, ctrl):
    # Approximate one common trunk rotation about fixed bilateral hip centres.
    # The mass is the sum of all parts above the femora, including the arms.
    z = mj.MjData(e.m)
    z.qpos[:] = e.fk.qpos
    mj.mj_forward(e.m, z)
    hip = np.mean([z.joint("hip_flexion_" + s).xanchor for s in "rl"], axis=0)
    inertia = 0.0
    legs = {e.m.body("femur_" + s).id for s in "rl"}
    for k in range(1, e.m.nbody):
        if e.m.body_parentid[k] in legs:
            legs.add(k)
        if k in legs:
            continue
        offset = z.xipos[k] - hip
        inertia += e.m.body_mass[k] * (
            offset[0] ** 2 + offset[2] ** 2
        ) + e.m.body_inertia[k] @ (z.ximat[k].reshape(3, 3)[1] ** 2)
    stiffness = sum(c.capacity[ctrl.hips] / c.span[ctrl.hips])
    return inertia, stiffness


def run(folder, ms, mode, src, task="dip", horizon=150, frozen=False, discrete=False):
    cls = DiscreteTrial if discrete else BackwardTrial
    e = cls(posture="girdle", ms=ms, task=task, horizon=horizon)
    try:
        if frozen:
            import torch
            from stable_baselines3 import PPO

            torch.set_num_threads(1)
            policy = PPO(
                "MlpPolicy",
                e,
                n_steps=16,
                batch_size=16,
                n_epochs=1,
                device="cpu",
                seed=7,
                policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
            )
            before = [p.detach().clone() for p in policy.policy.parameters()]
            noise = []
        o, _ = e.reset(seed=7)
        obs = [o]
        commands = []
        m = Monitor(e)
        c = Controller(e)
        start = c.goal.copy()
        end = target(e, c)[0] if task == "dip" else start
        if mode == "original":
            with np.load(src / f"dip-{ms}.npz") as z:
                saved = z["obs"]
                actions = z["commands"]
            np.testing.assert_array_equal(o, saved[0])
        else:
            ctrl = Balance(
                e,
                m,
                c,
                "upright"
                if mode
                in (
                    "tracking",
                    "event",
                    "gravity",
                    "smooth",
                    "proximal",
                    "leg",
                    "motion",
                    "damped",
                    "damped_motion",
                )
                else mode,
            )
        if mode in ("gravity", "proximal", "leg", "motion", "damped", "damped_motion"):
            channels, initial = support_moment(e, start, mode)
        if mode in ("damped", "damped_motion"):
            inertia, stiffness = hip_terms(e, c, ctrl)
            ctrl.pitch_lead = 2 * np.sqrt(inertia / stiffness)
            print(
                "nominal hip inertia, stiffness, lead",
                inertia,
                stiffness,
                ctrl.pitch_lead,
                flush=True,
            )
        data = []
        with patch.object(e.session.live.knee, "step", m.after):
            shift = 0
            for i in range(horizon):
                if mode == "event" and e.bottom and i < 50 and not shift:
                    shift = 100 - 2 * i
                w = np.sin(np.pi * min((i + 1 + shift) / 100, 1)) ** 2
                if mode == "smooth":
                    phase = max(0, 1 - abs((i + 1) / 50 - 1))
                    w = phase**3 * (10 - 15 * phase + 6 * phase**2)
                c.goal = start + w * (end - start)
                if mode in (
                    "gravity",
                    "proximal",
                    "leg",
                    "motion",
                    "damped",
                    "damped_motion",
                ):
                    _, now = support_moment(e, c.goal, mode)
                    c.goal[channels] += (
                        c.span[channels] * (now - initial) / c.capacity[channels]
                    )
                if mode in ("tracking", "motion", "damped_motion") and i < 100:
                    c.goal += (
                        0.04 * np.pi * np.sin(2 * np.pi * (i + 1) / 100) * (end - start)
                    )
                if mode == "original":
                    a = actions[i]
                    np.testing.assert_array_equal(a, c.action(e.fk))
                else:
                    a = ctrl.action()
                if frozen:
                    proposal = policy.predict(o, deterministic=False)[0]
                    residual = proposal * abs(proposal)
                    final = np.clip(c.base + a + residual, 0.0, 1.0) - c.base
                    noise.append(
                        [
                            np.mean(v.astype(float) ** 2)
                            for v in (proposal, residual, final - a)
                        ]
                    )
                    a = final
                prev = e.vcom[0]
                o, _, t, l, r = e.step(a)
                if mode == "original":
                    np.testing.assert_array_equal(o, saved[i + 1])
                commands.append(a)
                obs.append(o)
                if r["valid_transition"]:
                    data.append(m.summarize(r, prev))
                if t or l:
                    break
        label = f"{task}-{mode}-{ms}" + (f"-h{horizon}" if horizon != 150 else "")
        report = {
            "horizon": horizon,
            "mode": mode,
            "task": task,
            "ms": ms,
            "valid": len(data),
            "first": m.first,
            "stop_ms": m.clock.steps * ms,
            "reason": r["reason"],
            "success": r["success"],
            "lock": e.lock,
            "bottom": e.bottom,
            "stable": sum(x[21] for x in data),
            "mass_kg": m.mass,
            "initial_mm": (m.x0 - m.ground0) * 1000,
            "peak_drop_mm": max(x[1] for x in data),
            "last": data[-1][:6],
        }
        if discrete:
            label += "-discrete"
            report.update(
                discrete=True,
                peak_positive_side_J=e.surface.peak,
                refinements=e.surface.refinements,
            )
        if frozen:
            if not all(
                torch.equal(p, q)
                for p, q in zip(before, policy.policy.parameters(), strict=True)
            ):
                raise ValueError("weights")
            label += "-frozen"
            report.update(
                frozen_seed=7,
                unchanged=True,
                rms_raw_quadratic_applied=np.sqrt(np.mean(noise, axis=0)).tolist(),
            )
        if r["valid_transition"]:
            report["energy"] = e.surface.work(m.clock.gaps)
        print(label, report, flush=True)
        report.update(columns=COLUMNS, trace=np.round(data, 8).tolist())
        (folder / (label + ".json")).write_text(
            json.dumps(report, allow_nan=False) + "\n"
        )
        np.savez_compressed(folder / (label + ".npz"), obs=obs, commands=commands)
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--src", type=Path)
    p.add_argument(
        "--mode",
        default="original",
        choices=[
            "original",
            "capture",
            "pressure",
            "integral",
            "torso",
            "split",
            "momentum",
            "combined",
            "spine",
            "upright",
            "tracking",
            "pivot",
            "elastic",
            "event",
            "gravity",
            "smooth",
            "proximal",
            "leg",
            "motion",
            "damped",
            "damped_motion",
        ],
    )
    p.add_argument("--ms", type=float, default=0.5, choices=(0.5, 0.25))
    p.add_argument("--task", default="dip", choices=("dip", "stand"))
    p.add_argument("--horizon", type=int, choices=[150, 200], default=150)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--discrete", action="store_true")
    a = p.parse_args()
    if a.mode == "original" and (
        a.src is None or a.task != "dip" or a.horizon != 150 or a.frozen or a.discrete
    ):
        p.error("original requires the CPU146 dip folder and matched settings")
    a.folder.mkdir(exist_ok=True, parents=True)
    run(a.folder, a.ms, a.mode, a.src, a.task, a.horizon, a.frozen, a.discrete)
