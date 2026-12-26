"""Use frozen policy actions as residual commands or as recruitment preferences."""

import argparse
import json
from pathlib import Path

import numpy as np
from muscle_qp import allocate
from rib_backward import BackwardTrial, DiscreteTrial
from stand_regulate import Controller


def odds(p, a):
    """Compose neutral-centered odds. Exact endpoints keep the full actuator range."""
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    if (
        a.shape != p.shape
        or np.any((p < 0) | (p > 1) | (abs(a) > 1))
        or not np.isfinite([p, a]).all()
    ):
        raise ValueError("command")
    pos = p * (1 + a)
    neg = (1 - p) * (1 - a)
    u = np.divide(pos, pos + neg, out=p.copy(), where=(pos + neg) > 0)
    # At a saturated baseline there is only one available direction.
    return np.where((p == 0) | (p == 1), np.clip(p + a, 0, 1), u)


def response(ctrl, d, a, mode):
    if mode == "direct":
        return a
    if mode == "odds":
        return odds(ctrl.base + ctrl.action(d), a.astype(float)) - ctrl.base
    if mode == "offset":
        return np.clip(ctrl.action(d) + a, -ctrl.base, 1 - ctrl.base)
    if mode != "preference":
        raise ValueError(mode)
    delta = (ctrl.goal - d.qpos[ctrl.position] - 0.04 * d.qvel[ctrl.speed]) / ctrl.span
    return allocate(ctrl.A, ctrl.A @ ctrl.base + delta, ctrl.base + a) - ctrl.base


class ResidualStand(DiscreteTrial):
    """Declared residual action interface. No task trajectory or torque actuation."""

    def __init__(self, *, task="stand", ms=0.5):
        super().__init__(task=task, posture="girdle", ms=ms, horizon=150)
        self.config = (*self.config, "stand-odds-v1")

    def reset(self, **kw):
        result = super().reset(**kw)
        self.control = Controller(self)
        return result

    def step(self, action):
        a = np.asarray(action)
        if a.shape != (438,) or not np.all(np.isfinite(a) & (abs(a) <= 1)):
            raise ValueError("policy command")
        base = self.control.base + self.control.action(self.fk)
        command = odds(base, a)
        out = super().step(command - self.bias)
        out[-1]["policy_delta_rms"] = float(np.sqrt(np.mean((self.last - base) ** 2)))
        return out


def report(e, actions, mode, folder, policy=None, seed=7):
    o, _ = e.reset(seed=seed)
    ctrl = Controller(e)
    states = [o]
    records = []
    commands = []
    requests = []
    longest = 0
    for i in range(e.horizon):
        a = (
            policy.predict(o, deterministic=False)[0]
            if policy is not None
            else actions[i]
        )
        u = response(ctrl, e.fk, a, mode)
        o, _, t, l, info = e.step(u)
        longest = max(longest, e.lock)
        states.append(o)
        commands.append(u)
        requests.append(a)
        records.append(
            [
                e.session.clock.steps * e.m.opt.timestep * 1000,
                int(info["valid_transition"]),
                int(info.get("stable", False)),
                *np.degrees([e.fk.joint("knee_angle_" + s).qpos[0] for s in "rl"]),
                *e.session.clock.gaps,
            ]
        )
        if t or l:
            break
        if policy is None and i + 1 == len(actions):
            break
    key = (
        ("frozen" if policy is not None else "matched")
        + "-"
        + mode
        + (f"-{seed}" if seed != 7 else "")
    )
    if e.m.opt.timestep != 0.0005:
        key += f"-dt{e.m.opt.timestep * 1000}"
    r = {
        "seed": seed,
        "mode": mode,
        "ms": e.m.opt.timestep * 1000,
        "reason": info["reason"] if t or l else "prefix_end",
        "time_ms": records[-1][0],
        "valid": sum(x[1] for x in records),
        "stable": sum(x[2] for x in records),
        "longest_ms": longest * 10,
        "minimum_mm": e.session.clock.rib_gap.minimum.tolist(),
        "raw_rms": float(np.sqrt(np.mean(np.square(requests)))),
        "applied_rms": float(
            np.sqrt(np.mean((np.clip(ctrl.base + commands, 0, 1) - ctrl.base) ** 2))
        ),
    }
    if info["valid_transition"]:
        r.update(e.surface.work(e.session.clock.gaps))
    print(key, r, flush=True)
    r["columns"] = [
        "time_ms",
        "valid",
        "stable",
        "right_knee_deg",
        "left_knee_deg",
        "gap_l_mm",
        "gap_r_mm",
    ]
    r["trace"] = np.round(records, 7).tolist()
    np.savez_compressed(
        folder / (key + ".npz"), obs=states, requests=requests, commands=commands
    )
    (folder / (key + ".json")).write_text(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--frozen", action="store_true")
    p.add_argument(
        "--modes", nargs="+", default=["direct", "offset", "preference", "odds"]
    )
    a = p.parse_args()
    if not a.frozen and a.seed != 7:
        p.error("the recorded commands use seed 7")
    a.folder.mkdir(exist_ok=True, parents=True)
    e = BackwardTrial(posture="girdle", ms=a.ms, horizon=150)
    try:
        with np.load(a.src / "girdle-sample.npz") as z:
            actions = z["commands"]
        for mode in a.modes:
            model = None
            if a.frozen:
                import torch
                from stable_baselines3 import PPO

                torch.set_num_threads(1)
                model = PPO(
                    "MlpPolicy",
                    e,
                    n_steps=16,
                    batch_size=16,
                    n_epochs=1,
                    device="cpu",
                    seed=a.seed,
                    policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
                )
                before = [v.detach().clone() for v in model.policy.parameters()]
            report(e, actions, mode, a.folder, model, a.seed)
            if a.frozen and not all(
                torch.equal(p, q)
                for p, q in zip(before, model.policy.parameters(), strict=True)
            ):
                raise ValueError("updated")
    finally:
        e.close()
