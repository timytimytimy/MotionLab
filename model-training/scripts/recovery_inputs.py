"""Opt-in, dimensionless observations for the original dip policy and allocator."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np


def torso(m, d, initial):
    rel = d.body("torso").xmat.reshape(3, 3) @ initial.T
    J = np.empty((3, m.nv))
    mj.mj_jacBody(m, d, None, J, m.body("torso").id)
    return np.arctan2(rel[0, 2], rel[2, 2]), J[1] @ d.qvel


def encode(obs, goal, height, gravity, center, pitch, rate):
    # Only state features change. Phase flags still occupy the first two columns.
    if min(goal, height, gravity) <= 0:
        raise ValueError("scales")
    time = np.sqrt(height / gravity)
    angle = goal / height
    result = np.r_[obs.astype(float), pitch / angle, rate * time / angle]
    result[4] = (obs[4] * 0.1 - center) / goal
    result[[3, 5]] *= time / goal
    if not np.isfinite(result).all():
        raise ValueError("nonfinite state")
    return result.astype(np.float32)


def prepare(src, dest):
    with np.load(src / "decoder.npz") as z:
        prior = dict(z)
    w = np.load(src / "actor.npy")
    if (
        w.shape != (4, 2)
        or prior["basis"].shape[0] != 2
        or "observation_layout" in prior
    ):
        raise ValueError("use the original phase-only search initialization")
    dest.mkdir(parents=True, exist_ok=False)
    np.savez(dest / "decoder.npz", **prior, observation_layout="balance-v1")
    np.save(dest / "actor.npy", w)


def frozen(src, folder):
    """Pair fresh inputs against existing raw trajectory prefixes, without updates."""
    from bridge_pair import write
    from dip_evaluate import Push
    from dip_policy import Dip

    with np.load(src / "decoder.npz") as f:
        prior = dict(f)
    W = np.zeros((4, 11), np.float32)
    W[:, :2] = np.load(src / "actor.npy")
    env = Dip(prior)
    ends = []
    try:
        for force in (20, -20):
            with np.load(folder / f"dip-original-0.5-{force}.npz") as z:
                ref = z["obs"]
            o, _ = env.reset(seed=7)
            env.body.session.live.knee.test_push = Push(force)
            np.testing.assert_array_equal(env.raw, ref[0])
            for i in range(25):
                a = W @ o
                np.testing.assert_array_equal(a, W[:, :2] @ o[:2])
                o, _, stop, cut, info = env.step(a)
                if stop or cut or not info["valid_transition"]:
                    raise ValueError("short probe")
                np.testing.assert_array_equal(env.raw, ref[i + 1])
            ends.append(o)
        diff = ends[0] - ends[1]
        np.testing.assert_array_equal(W @ diff, np.zeros(4))
        b = env.body
        tau = np.sqrt(b.z0 / (-b.m.opt.gravity[2]))
        result = {
            "checked_states": 52,
            "shape": list(env.observation_space.shape),
            "time_s": tau,
            "goal_m": b.goal,
            "height_m": b.z0,
            "dx_m": float(diff[4] * b.goal),
            "vx_m_s": float(diff[5] * b.goal / tau),
            "scaled_dx": float(diff[4]),
            "scaled_vx": float(diff[5]),
            "scaled_pitch": float(diff[-2]),
            "scaled_rate": float(diff[-1]),
            "action_rms": 0.0,
        }
        print(result, flush=True)
        write(folder / "inputs.json", result)
    finally:
        env.close()


def verify_policy(src, folder):
    """Check SB3 phase head save/reload on valid, training-only timeout recordings."""
    import tempfile

    import torch
    from bridge_pair import write
    from dip_policy import Dip
    from dip_train import timeout_actor
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    with np.load(src / "decoder.npz") as z:
        prior = dict(z)
    env = Dip(prior)
    checked = 0
    maxerr = 0.0
    try:
        env.reset(seed=7)
        b = env.body
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            seed=7,
            n_steps=768,
            policy_kwargs={"net_arch": {"pi": [], "vf": [32]}, "log_std_init": -5.0},
        )
        head = model.policy.action_net
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
            head.weight[:, :2].copy_(torch.tensor(timeout_actor(prior)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "initial.zip"
            model.save(path)
            saved = PPO.load(path, device="cpu")
        d = mj.MjData(b.m)
        for i in range(4):
            with np.load(folder / "course" / f"case{i}.npz") as f:
                states, old, actions = f["obs"], f["states"], f["actions"]
                if str(f["reason"]) != "timeout" or len(states) != 151:
                    raise ValueError("expected complete timeout")
            transformed = []
            for x, obs in zip(states[:-1], old[:-1], strict=True):
                d.qpos[:] = x[:136]
                d.qvel[:] = x[136:271]
                mj.mj_kinematics(b.m, d)
                mj.mj_comPos(b.m, d)
                transformed.append(
                    encode(
                        obs,
                        b.goal,
                        b.z0,
                        -b.m.opt.gravity[2],
                        env.center,
                        *torso(b.m, d, env.upright),
                    )
                )
            features = np.asarray(transformed)
            a = saved.predict(features, deterministic=True)[0]
            np.testing.assert_array_equal(
                a, model.predict(features, deterministic=True)[0]
            )
            np.testing.assert_array_equal(a, actions)
            maxerr = max(maxerr, float(np.max(abs(a - actions))))
            checked += len(a)
        if saved.num_timesteps or model.num_timesteps:
            raise ValueError("unexpected training")
        result = {
            "steps": checked,
            "action_max_error": maxerr,
            "trained_steps": saved.num_timesteps,
        }
        write(folder / "reload.json", result)
        print(result)
    finally:
        env.close()


if __name__ == "__main__":
    source, out, folder = map(Path, sys.argv[1:])
    prepare(source, out)
    frozen(out, folder)
    verify_policy(out, folder)
