"""A causal one-channel leg command. The postural feedback acts through muscle recruitment."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from body_checkpoint import checksum
from dip_balance import COLUMNS, Balance, Monitor, hip_terms, support_moment
from dip_feedback import target
from rib_backward import DiscreteTrial
from stand_regulate import Controller
from stand_residual import odds


def advance(x, v, u, w, h=0.01):
    """Exact update for a constant request and a critically damped second-order filter."""
    if not (0 <= u <= 1 and w > 0 and h > 0 and np.isfinite([x, v, u, w, h]).all()):
        raise ValueError("request")
    err = x - u
    k = v + w * err
    decay = np.exp(-w * h)
    return u + (err + h * k) * decay, (v - h * w * k) * decay


class Intent:
    def __init__(self, e):
        self.c = c = Controller(e)
        self.start = c.goal.copy()
        self.vector = target(e, c)[0] - self.start
        self.axes, self.initial = support_moment(e, self.start, "gravity")
        self.monitor = m = Monitor(e)
        self.balance = b = Balance(e, m, c, "upright")
        inertia, stiffness = hip_terms(e, c, b)
        self.w = np.sqrt(stiffness / inertia)
        b.pitch_lead = 2 / self.w
        self.x = self.v = 0.0

    def command(self, e, a):
        self.x, self.v = advance(self.x, self.v, a[0], self.w)
        c = self.c
        c.goal = self.start + self.vector * self.x
        _, now = support_moment(e, c.goal, "gravity")
        j = self.axes
        c.goal[j] += c.span[j] * (now - self.initial) / c.capacity[j]
        c.goal += 0.04 * self.v * self.vector
        baseline = self.balance.action()
        return baseline if len(a) == 1 else odds(c.base + baseline, a[1:]) - c.base

    def memory(self):
        m = self.monitor
        return np.array(
            [self.x, self.v, *self.balance.integral, m.last_cop, *m.last_force],
            dtype=float,
        )

    def state(self):
        m = self.monitor
        return {
            "memory": self.memory().tolist(),
            "omega": float(self.w),
            "origin": float(m.x0),
            "ground": float(m.ground0),
            "rotation": self.balance.initial.tolist(),
            "first": m.first.copy(),
        }

    def restore(self, state):
        a = np.array(state["memory"], dtype=float)
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError("controller state")
        self.x, self.v = a[:2]
        self.balance.integral = a[2:4].copy()
        m = self.monitor
        m.last_cop = a[4]
        m.last_force = a[5:].copy()
        self.w = state["omega"]
        self.balance.pitch_lead = 2 / self.w
        self.balance.initial = np.asarray(state["rotation"])
        m.x0 = state["origin"]
        m.ground0 = state["ground"]
        m.first = state["first"].copy()


def integrated_reward(value, event, horizon):
    """Average running quality over the allotted duration, retain one-off task events."""
    if not np.isfinite([value, event]).all() or horizon <= 0 or event not in (0, 2, 8):
        raise ValueError("reward terms")
    return float(event + (value - event) / horizon)


class IntentEnv(gym.Wrapper):
    """Single leg demand [0,1] plus optional 438 signed residuals. Elapsed clock excluded."""

    def __init__(self, *, ms=0.5, residual=False, integrated=False):
        super().__init__(
            DiscreteTrial(task="dip", posture="girdle", ms=ms, horizon=150)
        )
        n = 438 if residual else 0
        self.action_space = gym.spaces.Box(
            np.r_[0.0, -np.ones(n)].astype(np.float32), np.ones(n + 1, dtype=np.float32)
        )
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1160,), np.float32)
        self.integrated = integrated
        self.signature = ["intent-v1", n, *self.env.config] + (
            ["integrated"] if integrated else []
        )

    def observe(self, o):
        return np.concatenate((o[:-1], self.ctrl.memory())).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        saved = (options or {}).get("checkpoint")
        if saved is not None:
            if (
                saved["config"] != self.signature
                or checksum(saved["state"]) != saved["hash"]
            ):
                raise ValueError("intent checkpoint")
            options = {"checkpoint": saved["state"]["env"]}
        o, info = self.env.reset(seed=seed, options=options)
        self.ctrl = Intent(self.env)
        if saved is not None:
            self.ctrl.restore(saved["state"]["controller"])
        self.raw = o
        return self.observe(o), info

    def checkpoint(self):
        state = {"env": self.env.checkpoint(), "controller": self.ctrl.state()}
        return {
            "state": state,
            "config": self.signature.copy(),
            "hash": checksum(state),
        }

    def step(self, action):
        a = np.asarray(action, dtype=float)
        if self.env.done:
            raise RuntimeError("reset required")
        if a.shape != self.action_space.shape or not np.all(
            (self.action_space.low <= a) & (a <= self.action_space.high)
        ):
            raise ValueError("intent command")
        e = self.env
        self.applied = self.ctrl.command(e, a)
        m = self.ctrl.monitor
        vx = e.vcom[0]
        with patch.object(e.session.live.knee, "step", m.after):
            self.raw, r, t, l, info = e.step(self.applied)
        if info["valid_transition"]:
            info["balance"] = m.summarize(info, vx)
        if self.integrated:
            info["raw_reward"] = r
            if info["valid_transition"] and info["reason"] != "fall":
                r = integrated_reward(r, info["terms"]["task"], e.horizon)
        return self.observe(self.raw), r, t, l, info


def run(folder, ms, hold=None):
    wrapper = IntentEnv(ms=ms)
    e = wrapper.env
    try:
        wrapper.reset(seed=7)
        obs = [wrapper.raw]
        ctrl = wrapper.ctrl
        m = ctrl.monitor
        data = []
        actions = []
        filters = []
        for _ in range(e.horizon):
            u = float(not e.bottom) if hold is None else hold
            _, r, t, l, info = wrapper.step([u])
            actions.append(wrapper.applied)
            obs.append(wrapper.raw)
            if info["valid_transition"]:
                data.append(info["balance"])
                filters.append([u, ctrl.x, ctrl.v, r])
                if len(data) % 10 == 0:
                    print(
                        len(data),
                        np.round([ctrl.x, data[-1][1], data[-1][2], data[-1][22]], 4),
                        e.bottom,
                        e.lock,
                        flush=True,
                    )
            if t or l:
                break
        label = f"intent-{ms}" if hold is None else f"hold-{hold}-{ms}"
        d = {
            "ms": ms,
            "task": "dip",
            "discrete": True,
            "mode": "intent" if hold is None else "hold",
            "horizon": e.horizon,
            "valid": len(data),
            "first": m.first,
            "reason": info["reason"],
            "success": info["success"],
            "stop_ms": e.session.clock.steps * ms,
            "stable": sum(x[21] for x in data),
            "lock": e.lock,
            "peak_drop_mm": max(x[1] for x in data),
            "peak_positive_side_J": e.surface.peak,
            "columns": COLUMNS,
            "trace": np.round(data, 8).tolist(),
            "filters": np.round(filters, 9).tolist(),
            "omega": ctrl.w,
        }
        if info["valid_transition"]:
            d["energy"] = e.surface.work(e.session.clock.gaps)
        print(label, d["reason"], d["peak_drop_mm"], e.lock, flush=True)
        (folder / (label + ".json")).write_text(json.dumps(d, allow_nan=False) + "\n")
        np.savez_compressed(folder / (label + ".npz"), obs=obs, commands=actions)
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    p.add_argument("--hold", type=float, nargs="+")
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for hold in a.hold or [None]:
        run(a.folder, a.ms, hold)
