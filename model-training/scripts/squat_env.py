"""Gymnasium adapter for the native 438-channel unassisted body, 100 Hz."""

import os
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import mujoco as mj
import numpy as np
from body_checkpoint import checksum
from body_session import Session


class Unloaded(Session):
    """An explicit free-hand development posture, not measured resting anatomy."""

    def initial_pose(self, folder):
        if getattr(self, "stance", None) is not None:

            def initialize(body, ex):
                from high_knee import stance
                from trc_ranges import violations

                q = stance(ex.m, ex.curves, self.stance)
                if list(violations(ex.m, q)) or not np.isclose(
                    np.linalg.norm(q[3:7]), 1
                ):
                    raise ValueError("invalid initial stance")
                body.root[:] = q[:7]
                return {n: q[ex.m.joint(n).qposadr[0]] for n in ex.names}

            return initialize
        base = super().initial_pose(folder)

        def seed(body, ex):
            q = base(body, ex)
            # Maximum worst-case angular clearance for a common finger curl.
            # No joints share a coordinate during integration.
            axes = [
                f"{prefix}{i}_flexion_{side}"
                for side in "lr"
                for i in range(2, 6)
                for prefix in ("mcp", "pm", "md")
            ]
            ranges = np.array([ex.m.joint(n).range for n in axes])
            lower, upper = max(ranges[:, 0]), min(ranges[:, 1])
            if lower >= upper:
                raise ValueError("no common curl interval")
            q.update(dict.fromkeys(axes, (lower + upper) / 2))
            if self.posture != "source":
                from stand_balance import pose_delta

                q.update(pose_delta(self.posture))
            return q

        return seed


class SquatEnv(gym.Env):
    metadata: ClassVar = {"render_modes": []}

    def __init__(
        self,
        *,
        horizon=150,
        task="stand",
        start="stand",
        ms=0.5,
        posture="source",
        action_map="linear",
        stance=None,
    ):
        if task not in ("stand", "dip", "bridge", "shallow") or start not in (
            "stand",
            "shallow",
        ):
            raise ValueError("unknown development task")
        if posture not in ("source", "girdle", "girdle_thumb") or (
            start != "stand" and posture == "girdle_thumb"
        ):
            raise ValueError("unsupported standing seed")
        if action_map not in ("linear", "quadratic"):
            raise ValueError("unknown excitation mapping")
        self.action_map = action_map
        self.config = (task, start, ms, horizon, posture, "rib-v1", action_map)
        from high_knee import model_id

        self.high_flexion = model_id() != "legacy"
        if self.high_flexion:
            self.config += (model_id(),)
            from high_knee import HIP_SPACING

            if HIP_SPACING.get() != 100:
                self.config += ("hip-spacing", HIP_SPACING.get())
        self.end_stops = False
        self.task = task
        self.start = start
        self.horizon = horizon
        self.session = Unloaded(
            Path(os.environ["TSM_DIR"]),
            Path(os.environ["DN_PROBE"]),
            ms,
            horizon,
            squat=True,
            fiber_start="static",
            include_levator=True,
            lumbar_image=True,
            knee_deg=25 if start == "shallow" else 0,
            physical_frames=True,
            full_domain=True,
            reduced_knees=True,
            reuse=True,
            end_on_contact=True,
        )
        if os.getenv("MOTIONLAB_WEB_BODY"):
            from high_knee import model_id

            self.config += (model_id(),)
        if stance is not None:
            import hashlib

            if start != "stand":
                raise ValueError("stance requires standing reset")
            self.session.stance = np.array(stance, dtype=float, copy=True)
            self.config += (hashlib.sha256(self.session.stance.tobytes()).hexdigest(),)
        self.session.posture = posture
        self.action_space = gym.spaces.Box(-1.0, 1.0, (438,), np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (136 + 135 + 438 * 2 + 7,), np.float32
        )
        self.done = True

    def observe(self, o):
        # Forward kinematics on a scratch data object so rewards cannot modify physics.
        m, d = self.m, self.fk
        d.qpos[:] = o["qpos"]
        d.qvel[:] = o["qvel"]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_subtreeVel(m, d)
        self.com = d.subtree_com[1].copy()
        self.vcom = d.subtree_linvel[1].copy()
        return np.concatenate(
            [
                o["qpos"],
                o["qvel"],
                o["activation"],
                self.last,
                self.loads,
                [
                    self.goal,
                    float(self.bottom),
                    self.lock / 50,
                    self.z0,
                    self.elapsed / self.horizon,
                ],
            ]
        ).astype(np.float32)

    def enable_end_stops(self):
        if not self.done:
            raise RuntimeError("configure stops before reset")
        if not self.end_stops:
            self.config += ("unilateral-v1",)
            self.end_stops = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        saved = (options or {}).get("checkpoint")
        if saved is not None and (
            saved["config"] != list(self.config)
            or checksum(saved["state"]) != saved["hash"]
        ):
            raise ValueError("task checkpoint")
        state = saved["state"] if saved else {}
        o = self.session.reset(snapshot=state.get("body"))
        self.m = self.session.live.boundary[1].model
        if self.end_stops:
            from joint_stops import EndStops

            knee = self.session.live.knee
            knee.stops = EndStops(self.m, knee.keep)
        from stand_balance import Gap

        try:
            clock = self.session.clock
            clock.rib_gap = Gap(self.m)
            clock.gaps = clock.rib_gap(o["qpos"])
            if not all(np.isfinite(x) and x > 0 for x in clock.gaps):
                raise ValueError("scapula_rib at reset")
        except Exception:
            self.close()
            raise
        self.fk = mj.MjData(self.m)
        if (self.m.nq, self.m.nv, len(self.session.names)) != (136, 135, 438):
            raise ValueError("unexpected body")
        self.bias = self.session.live.joint.activation.copy()
        self.last = np.array(state.get("last", self.bias))
        self.loads = np.array(state.get("loads", [0.0, 0.0]))
        self.lock = state.get("lock", 0)
        self.elapsed = state.get("elapsed", 0)
        self.bottom = state.get("bottom", False)
        self.goal = {"stand": 0.0, "dip": 0.04, "bridge": 0.08, "shallow": 0.12}[
            self.task
        ]
        self.z0 = 0.0
        self.observe(o)
        self.z0 = state.get("z0", float(self.com[2]))
        self.done = False
        return self.observe(o), {"channels": len(self.session.names)}

    def checkpoint(self):
        if self.done:
            raise RuntimeError("episode closed")
        state = {
            "body": self.session.checkpoint(),
            "last": self.last.tolist(),
            "loads": self.loads.tolist(),
            "lock": self.lock,
            "elapsed": self.elapsed,
            "bottom": self.bottom,
            "z0": self.z0,
        }
        return {
            "state": state,
            "config": list(self.config),
            "hash": checksum(state),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("reset required")
        a = np.asarray(action)
        if a.shape != (438,) or not np.all((a >= -1) & (a <= 1)):
            raise ValueError("excitation action")
        # A policy coordinate change only. Keep the whole excitation interval
        # reachable, including both endpoints, without altering activation laws.
        if self.action_map == "quadratic":
            a = a * np.abs(a)
        u = np.clip(self.bias + a, 0, 1)
        smooth = float(np.mean((u - self.last) ** 2))
        prev = self.vcom[2]
        o, stop, limit, raw = self.session.step(u)
        self.elapsed += 1
        self.last = u
        rows = raw["support"]
        self.loads = np.array([r["avg_N"] for r in rows] or [0.0, 0.0]) / (
            self.m.body_subtreemass[1] * 9.81
        )
        obs = self.observe(o)
        if stop:
            self.done = True
            return (
                obs,
                0.0 if self.end_stops else -5.0,
                not self.end_stops,
                self.end_stops,
                {
                    "reason": raw["invalid_reason"],
                    "success": False,
                    "valid_transition": False,
                    "substep": raw["substep"],
                },
            )
        d = self.fk
        foot = np.mean(
            [d.body(n + "_" + s).xpos for s in "rl" for n in ("calcn", "toes")], axis=0
        )
        drift = float(np.linalg.norm(self.com[:2] - foot[:2]))
        low = self.com[2] < 0.45
        if low and self.high_flexion:
            # A folded body can have a low COM while supported. Preserve head
            # and drift checks and reject ground collapse or loss of both feet.
            low = not (
                all(
                    d.body("femur_" + side).xpos[2] < d.body("tibia_" + side).xpos[2]
                    for side in "rl"
                )
                and d.body("torso").xpos[2] > 0
                and d.body("head").xpos[2] > d.body("torso").xpos[2]
                and all(r["min_N"] > 0 for r in rows)
            )
        fall = bool(d.body("head").xpos[2] < 0.55 or low or drift > 0.4)
        slip = max(r["max_move_mm"] for r in rows) * 0.001
        supported = bool(
            all(r["min_rear_N"] > 0 and r["min_N"] > 0 for r in rows) and slip < 0.03
        )
        speed = max(r["torso_peak_rad_s"] for r in rows)
        knee = float(np.mean([d.joint("knee_angle_" + s).qpos[0] for s in "rl"]))
        descent = self.z0 - self.com[2]
        new_bottom = bool(
            self.goal
            and not self.bottom
            and supported
            and descent >= self.goal
            and min(d.joint("knee_angle_" + s).qpos[0] for s in "rl") > 0.35
        )
        target = 0.0 if self.bottom else self.goal
        self.bottom |= new_bottom
        stable = bool(
            supported
            and abs(descent) < 0.025
            and speed < 0.5
            and drift < 0.10
            and all(
                r["knee_peak_rad"] < 0.30 and r["hip_peak_rad"] < 0.35 for r in rows
            )
        )
        self.lock = self.lock + 1 if stable and (self.bottom or not self.goal) else 0
        success = bool(self.lock >= 50 and self.goal and not fall)
        terminated = fall or success
        truncated = bool(limit and not terminated)
        self.done = terminated or truncated
        if self.done:
            self.session.close()
        # Development goals use COM descent, never competition depth.
        terms = {
            "height": 0.4 * np.exp(-(((descent - target) / 0.08) ** 2)),
            "balance": 0.25 * np.exp(-((drift / 0.1) ** 2)),
            "feet": 0.2 * float(supported),
            "torso": 0.15 / (1 + speed**2),
            "effort": -0.1 * np.mean(o["activation"] ** 2),
            "smooth": -0.1 * smooth,
            "task": 2.0 * new_bottom + 8.0 * success,
        }
        mass = self.m.body_subtreemass[1]
        impulse = sum(r["impulse_Ns"] for r in rows)
        err = mass * (self.vcom[2] - prev - self.m.opt.gravity[2] * 0.01) - impulse
        info = {
            "valid_transition": True,
            "reason": "fall"
            if fall
            else "recovered"
            if success
            else "timeout"
            if limit
            else "running",
            "success": success,
            "stable": stable,
            "terms": terms,
            "com_z": float(self.com[2]),
            "knee": knee,
            "slip_m": float(slip),
            "support_N": float(impulse * 100),
            "momentum_error_Ns": float(err),
            "lumbar_margin": raw["diagnostic"]["lumbar_margin_rad"],
            "bottom": self.bottom,
            "rib_gap_mm": tuple(self.session.clock.gaps),
        }
        return (
            self.observe(o),
            float(-5 if fall else sum(terms.values())),
            terminated,
            truncated,
            info,
        )

    def close(self):
        self.session.close()
        self.done = True
