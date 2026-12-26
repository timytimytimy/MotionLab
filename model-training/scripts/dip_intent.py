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


def trunk_change(path, drop):
    """One sagittal change between the initial frame and first down-crossing, no clock."""
    import csv

    with path.open() as f:
        rows = list(csv.DictReader(f))

    def point(k):
        return np.array([[float(r[k + "_" + a + "_m"]) for a in "xyz"] for r in rows])

    forward = sum(
        point(s + "_foot_toe")[0, :2] - point(s + "_foot_heel")[0, :2] for s in "lr"
    )
    if not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-6:
        raise ValueError("foot direction")
    forward /= np.linalg.norm(forward)
    delta = point("trunk_c7") - point("trunk_t12")
    z = point("com")[:, 2]
    if (
        not np.isfinite(delta).all()
        or not np.isfinite(z).all()
        or min(delta[:, 2]) <= 0
    ):
        raise ValueError("markers")
    angle = np.arctan2(delta[:, :2] @ forward, delta[:, 2])
    depth = z[0] - z
    if not (0 < drop <= max(depth)):
        raise ValueError("depth")
    j = int(np.flatnonzero(depth >= drop)[0])
    return float(np.interp(drop, depth[j - 1 : j + 1], angle[j - 1 : j + 1]) - angle[0])


class Intent:
    def __init__(self, e, trunk_delta=None):
        self.c = c = Controller(e)
        self.start = c.goal.copy()
        self.pitch = 0.0
        self.geometry = None
        if e.task == "shallow":
            end, self.geometry, self.pitch = target(
                e, c, free_pitch=True, trunk_delta=trunk_delta
            )
            self.vector = end - self.start
            print("geometry", self.geometry, flush=True)
        else:
            self.vector = target(e, c)[0] - self.start
        self.axes, self.initial = support_moment(e, self.start, "gravity")
        self.monitor = m = Monitor(e)
        self.balance = b = Balance(e, m, c, "upright")
        inertia, stiffness = hip_terms(e, c, b)
        self.w = np.sqrt(stiffness / inertia)
        b.pitch_lead = 2 / self.w
        self.x = self.v = 0.0

    def command(self, e, a):
        if getattr(self, "scripted", False):
            self.x, self.v = cycle(e.elapsed)
        else:
            self.x, self.v = advance(self.x, self.v, a[0], self.w)
        c = self.c
        c.goal = self.start + self.vector * self.x
        self.balance.pitch_goal = self.pitch * self.x
        self.balance.pitch_rate = self.pitch * self.v
        _, now = support_moment(e, c.goal, "gravity", self.balance.pitch_goal)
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

    def __init__(
        self, *, ms=0.5, residual=False, integrated=False, task="dip", trunk_delta=None
    ):
        if task not in ("dip", "shallow"):
            raise ValueError("task")
        super().__init__(DiscreteTrial(task=task, posture="girdle", ms=ms, horizon=150))
        n = 438 if residual else 0
        self.action_space = gym.spaces.Box(
            np.r_[0.0, -np.ones(n)].astype(np.float32), np.ones(n + 1, dtype=np.float32)
        )
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1160,), np.float32)
        self.trunk_delta = trunk_delta
        self.integrated = integrated
        self.signature = ["intent-v1", n, *self.env.config] + (
            ["integrated"] if integrated else []
        )

        if trunk_delta is not None:
            self.signature.append(trunk_delta)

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
        self.ctrl = Intent(self.env, self.trunk_delta)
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


def cycle(elapsed):
    # Isolated clocked control as in CPU147. Never enabled by IntentEnv.
    phase = min((elapsed + 1) / 100, 1.0)
    return np.sin(np.pi * phase) ** 2, np.pi * np.sin(
        2 * np.pi * phase
    ) if phase < 1 else 0.0


def leg_request(e, anticipate):
    if e.bottom:
        return 0.0
    if anticipate:
        projected = e.z0 - e.com[2] - 0.04 * min(0.0, e.vcom[2])
        if projected >= e.goal:
            return 0.0
    return 1.0


def run(
    folder, ms, hold=None, task="dip", trunk_csv=None, anticipate=False, scripted=False
):
    delta = trunk_change(trunk_csv, 0.12) if trunk_csv else None
    wrapper = IntentEnv(ms=ms, task=task, trunk_delta=delta)
    e = wrapper.env
    try:
        wrapper.reset(seed=7)
        obs = [wrapper.raw]
        ctrl = wrapper.ctrl
        ctrl.scripted = scripted
        m = ctrl.monitor
        data = []
        actions = []
        filters = []
        failure = None
        for _ in range(e.horizon):
            u = leg_request(e, anticipate) if hold is None else hold
            if scripted:
                u = cycle(e.elapsed)[0]
            try:
                _, r, t, l, info = wrapper.step([u])
            except ValueError as exc:
                if task != "shallow" or str(exc) != "invalid predicted shoulder gap":
                    raise
                failure = {
                    "reason": str(exc),
                    "last_gap_mm": (e.surface.gaps * 1000).tolist(),
                    "candidate_gap_mm": e.surface.probe.minimum.tolist(),
                    "rejected_step": e.session.clock.steps + 1,
                }
                info = {"valid_transition": False, "success": False, "reason": str(exc)}
                print("rejected", failure, flush=True)
                break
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
        if task == "shallow":
            label = ("markers-" if trunk_csv else "shallow-") + label
        if anticipate:
            label = "brake-" + label
        if scripted:
            label = "cycle-" + label
        d = {
            "ms": ms,
            "task": task,
            "discrete": True,
            "mode": "cycle"
            if scripted
            else "brake"
            if anticipate
            else "intent"
            if hold is None
            else "hold",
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
        if failure is not None:
            d["failure"] = failure
        if ctrl.geometry is not None:
            d["geometry"] = ctrl.geometry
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
    p.add_argument("--task", choices=["dip", "shallow"], default="dip")
    p.add_argument("--trunk-csv", type=Path)
    p.add_argument("--anticipate", action="store_true")
    p.add_argument("--cycle", action="store_true")
    a = p.parse_args()
    if a.cycle and (a.hold or a.anticipate or a.task != "shallow"):
        p.error("separate timed shallow trial")
    if a.anticipate and (a.hold or a.task != "shallow"):
        p.error("anticipation is a separate shallow trial")
    if a.trunk_csv and a.task != "shallow":
        p.error("trunk markers require shallow")
    a.folder.mkdir(parents=True, exist_ok=True)
    for hold in a.hold or [None]:
        run(a.folder, a.ms, hold, a.task, a.trunk_csv, a.anticipate, a.cycle)
