"""Frozen SB3 replay of the short standing probe. No optimizer or rollout reuse."""

import argparse
from pathlib import Path

import numpy as np
import torch
from squat_env import SquatEnv
from squat_ppo import sample
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stand_verify import witness


def run(folder, name, env_type=SquatEnv, *, action_map="linear", horizon=8):
    steps = 16 if horizon == 8 else horizon
    env = env_type(horizon=horizon, task="stand", posture=name, action_map=action_map)
    path = folder / (name + ".npz")
    rejected = path.with_suffix(".rejected.npz")
    if path.exists() or rejected.exists():
        raise FileExistsError("new output directory required")
    try:
        check_env(env)
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=steps,
            batch_size=steps,
            n_epochs=1,
            device="cpu",
            seed=7,
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
        )
        before = [p.detach().clone() for p in model.policy.parameters()]
        try:
            sample(model, path, name, action_map)
        except RuntimeError:
            if not rejected.exists():
                raise
            path = rejected
        if not all(
            torch.equal(p, q)
            for p, q in zip(before, model.policy.parameters(), strict=True)
        ):
            raise RuntimeError("unexpected update")
        with np.load(path) as z:
            if z["action_map"] != action_map or z["posture"] != name:
                raise ValueError("config")
            actions = z["commands"]
            for t, command in enumerate(actions):
                if t % horizon == 0:
                    o = env.reset(seed=7)[0]
                if path != rejected:
                    np.testing.assert_array_equal(o, z["observations"][t, 0])
                o, _, done, limit, info = env.step(command[0])
                if not info["valid_transition"]:
                    if (
                        path != rejected
                        or t + 1 != len(actions)
                        or info["substep"] != z["substep"]
                        or info["reason"] != z["reason"].item()
                    ):
                        raise ValueError("different termination")
                    pairs = (
                        witness(env) if info["reason"].startswith("scapula_rib") else []
                    )
                    print(
                        name,
                        "rejected",
                        t + 1,
                        info["substep"] * 0.5,
                        info["reason"],
                        "strict pairs",
                        pairs,
                        flush=True,
                    )
                    return
                if done or limit != ((t + 1) % horizon == 0):
                    raise ValueError("timeout")
            if path == rejected or len(actions) != steps:
                raise ValueError("invalid replay")
            print(name, "replayed", steps, "frozen steps")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--horizon", type=int, choices=(8, 150), default=8)
    p.add_argument("--action-map", choices=("linear", "quadratic"), default="linear")
    p.add_argument(
        "--poses", nargs="+", choices=("source", "girdle"), default=["source", "girdle"]
    )
    interface = p.add_mutually_exclusive_group()
    interface.add_argument("--native-rib", action="store_true")
    interface.add_argument("--elastic", action="store_true")
    opts = p.parse_args()
    env_type = SquatEnv
    if opts.native_rib:
        from rib_native import RibTrial

        env_type = RibTrial
    if opts.elastic:
        from rib_elastic import ElasticTrial

        env_type = ElasticTrial
    opts.folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for name in opts.poses:
        run(
            opts.folder,
            name,
            env_type,
            action_map=opts.action_map,
            horizon=opts.horizon,
        )
