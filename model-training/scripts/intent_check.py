"""Exercise a live, mid-movement checkpoint and the two residual layouts on private assets."""

import argparse
import json
from pathlib import Path

import numpy as np
from dip_intent import IntentEnv


def check(folder, ms):
    with np.load(folder / f"intent-{ms}.npz") as z:
        states, commands = z["obs"], z["commands"]
    ref = json.loads((folder / f"intent-{ms}.json").read_text())
    turn = next(i for i, x in enumerate(ref["trace"], 1) if x[20])
    e = IntentEnv(ms=ms)
    obs, _ = e.reset(seed=7)
    after = []
    try:
        for i in range(len(commands)):
            if not e.observation_space.contains(obs):
                raise ValueError("observation")
            np.testing.assert_array_equal(e.raw, states[i])
            # Bottom is in the observation. Do not read environment time or target poses.
            a = [1.0 - obs[-10]]
            if a[0] != ref["filters"][i][0]:
                raise ValueError("policy")
            obs, r, t, l, info = e.step(a)
            np.testing.assert_array_equal(e.applied, commands[i])
            np.testing.assert_array_equal(e.raw, states[i + 1])
            if (t or l) != (i + 1 == len(commands)):
                raise ValueError("terminal")
            if i + 1 == turn:
                checkpoint = json.loads(json.dumps(e.checkpoint(), allow_nan=False))
                initial = obs.copy()
            if turn <= i < turn + 3:
                after.append((obs.copy(), r, info["balance"]))
        if (
            info["success"] != ref["success"]
            or info["reason"] != ref["reason"]
            or e.env.lock != ref["lock"]
        ):
            raise ValueError("recovery")
    finally:
        e.close()
    if len(after) != 3:
        raise ValueError("no continuation")
    resume = IntentEnv(ms=ms)
    try:
        obs, _ = resume.reset(seed=7, options={"checkpoint": checkpoint})
        np.testing.assert_array_equal(initial, obs)
        for o, r, row in after:
            obs, reward, _, _, info = resume.step([0.0])
            np.testing.assert_array_equal(obs, o)
            np.testing.assert_array_equal(info["balance"], row)
            if r != reward:
                raise ValueError("reward")
    finally:
        resume.close()
    hybrid = IntentEnv(ms=ms, residual=True)
    try:
        try:
            hybrid.reset(options={"checkpoint": checkpoint})
        except ValueError as exc:
            if str(exc) != "intent checkpoint":
                raise
        else:
            raise ValueError("wrong layout accepted")
        hybrid.reset(seed=7)
        for i in range(3):
            hybrid.step(np.r_[1.0, np.zeros(438)])
            np.testing.assert_array_equal(hybrid.raw, states[i + 1])
        obs, _, _, _, info = hybrid.step(np.r_[1.0, np.linspace(-0.01, 0.01, 438)])
        if not info["valid_transition"] or np.array_equal(hybrid.raw, states[4]):
            raise ValueError("residual")
    finally:
        hybrid.close()
    return {
        "ms": ms,
        "exact_commands": len(commands),
        "exact_obs": len(states),
        "checkpoint_ms": 10 * turn,
        "resumed_steps": len(after),
        "zero_residual_steps": 3,
        "changed": True,
        "layout_rejected": True,
    }


def frozen(residual):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    seen = []

    class Inspect(BaseCallback):
        def _on_step(self):
            x = self.locals["infos"][0]
            if not x["valid_transition"] or self.locals["dones"][0]:
                raise ValueError("unexpected termination")
            if x["terms"]["task"] != 0:
                raise ValueError("unexpected milestone in short probe")
            seen.append(x["raw_reward"] / 150)
            return True

    e = IntentEnv(residual=residual, integrated=True)
    try:
        model = PPO(
            "MlpPolicy",
            e,
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            seed=7,
            device="cpu",
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
        )
        before = [p.detach().clone() for p in model.policy.parameters()]
        _, cb = model._setup_learn(
            model.n_steps, callback=Inspect(), reset_num_timesteps=False
        )
        cb.on_training_start({}, {})
        ok = model.collect_rollouts(model.env, cb, model.rollout_buffer, model.n_steps)
        cb.on_training_end()
        if (
            not ok
            or len(seen) != 16
            or not all(
                torch.equal(p, q)
                for p, q in zip(before, model.policy.parameters(), strict=True)
            )
        ):
            raise ValueError("rollout")
        b = model.rollout_buffer
        np.testing.assert_allclose(b.rewards[:, 0], seen, rtol=1e-6, atol=1e-8)
        if not all(
            np.isfinite(z).all()
            for z in (
                b.returns,
                b.advantages,
                b.values,
                b.actions,
                b.log_probs,
                b.observations,
            )
        ):
            raise ValueError("nonfinite rollout")
        return {
            "action_dim": b.actions.shape[-1],
            "obs_dim": b.observations.shape[-1],
            "windows": len(seen),
            "frozen": True,
            "reward_sum": float(sum(seen)),
            "peak_side_J": e.env.surface.peak,
        }
    finally:
        e.close()


def score_progress(folder):
    """Compare the four-output policy's reward on the same valid physical executions."""
    from dip_policy import progress

    out = {}
    for name in ("intent-0.5", "intent-0.25", "hold-0.0-0.5", "hold-0.5-0.5"):
        d = json.loads((folder / f"{name}.json").read_text())
        if d["reason"] not in ("timeout", "recovered"):
            raise ValueError("valid trajectories only")
        with np.load(folder / f"{name}.npz") as f:
            obs = f["obs"].astype(float)
        if obs.shape != (d["valid"] + 1, 1154):
            raise ValueError("raw observations")
        # Recompute only two scalar costs from private, recorded activation and input.
        effort = -0.1 * np.mean(obs[1:, 271:709] ** 2, axis=1)
        smooth = -0.1 * np.mean(np.diff(obs[:, 709:1147], axis=0) ** 2, axis=1)
        rewards = []
        previous = 0.0
        for i, (row, cost) in enumerate(
            zip(d["trace"], effort + smooth, strict=True), 1
        ):
            lock = round(obs[i, -3] * 50)
            if bool(obs[i, -4]) != bool(row[20]):
                raise ValueError("phase")
            now = progress(row[1] * 0.001, bool(row[20]), lock, 0.04)
            rewards.append(
                now - previous + cost + 3 * int(d["success"] and i == d["valid"])
            )
            previous = now
        out[name] = {
            "cost": (effort + smooth).tolist(),
            "total": float(sum(rewards)),
            "discounted": float(np.array(rewards) @ (0.99 ** np.arange(len(rewards)))),
        }
    return out


def full(folder):
    import torch
    from squat_ppo import sample
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = IntentEnv(integrated=True)
    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=150,
            batch_size=30,
            n_epochs=1,
            seed=7,
            device="cpu",
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
        )
        path = folder / "rollout.npz"
        result = sample(model, path, "girdle", "intent-v1-integrated")
        model.save(folder / "frozen-policy.zip")
        again = PPO.load(folder / "frozen-policy.zip", env=env, device="cpu")
        with np.load(path) as data:
            obs = data["observations"][:, 0]
            a = data["commands"][:, 0, 0]
            if obs.shape != (150, 1160) or not np.isfinite(obs).all():
                raise ValueError("obs layout")
            np.testing.assert_array_equal(
                model.predict(obs, deterministic=True)[0],
                again.predict(obs, deterministic=True)[0],
            )
            result.update(
                mean_command=float(a.mean()),
                zeros=int((a == 0).sum()),
                max_command=float(a.max()),
                same_reload=True,
                checked_observations=len(obs),
            )
        return result
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    if a.rescore:
        answer = score_progress(a.folder)
        (a.folder / "scores.json").write_text(
            json.dumps(answer, allow_nan=False) + "\n"
        )
        for name, row in answer.items():
            print(name, row["total"], row["discounted"])
        raise SystemExit(0)
    if a.full:
        answer = full(a.folder)
        (a.folder / "full.json").write_text(json.dumps(answer, allow_nan=False) + "\n")
        print(answer)
        raise SystemExit(0)
    if a.frozen:
        trials = [frozen(r) for r in (False, True)]
        (a.folder / "frozen.json").write_text(
            json.dumps(trials, allow_nan=False) + "\n"
        )
        print(trials)
        raise SystemExit(0)
    answer = check(a.folder, a.ms)
    (a.folder / f"resume-{a.ms}.json").write_text(
        json.dumps(answer, allow_nan=False) + "\n"
    )
    print(answer)
