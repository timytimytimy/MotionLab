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


def run(folder, name, env_type=SquatEnv):
    env = env_type(horizon=8, task="stand", posture=name)
    path = folder / (name + ".npz")
    rejected = path.with_suffix(".rejected.npz")
    if path.exists() or rejected.exists():
        raise FileExistsError("new output directory required")
    try:
        check_env(env)
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            device="cpu",
            seed=7,
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
        )
        before = [p.detach().clone() for p in model.policy.parameters()]
        try:
            sample(model, path, name)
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
            actions = z["commands"]
            for t, command in enumerate(actions):
                if t % 8 == 0:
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
                if done or limit != (t % 8 == 7):
                    raise ValueError("timeout")
            if path == rejected or len(actions) != 16:
                raise ValueError("invalid replay")
            print(name, "replayed 16 frozen steps")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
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
    for name in ("source", "girdle"):
        run(opts.folder, name, env_type)
