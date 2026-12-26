"""Replay a trained capacity checkpoint in the independent, single-world backend."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dip_backend import Simulation
from stable_baselines3 import PPO


def replay(decoder, folder, index, shallow=False):
    with np.load(decoder) as d, np.load(folder / "interface.npz") as meta:
        np.testing.assert_array_equal(d["names"], meta["names"])
        env = Simulation(
            {**dict(d), "basis": meta["basis"]},
            physics="reference",
            task="shallow" if shallow else "dip",
            reward_mode="C",
        )
        rich = bool(meta["rich"])
        hold = int(meta["hold"])
        scale, center = meta["scale"], meta["center"]
    model = PPO.load(folder / f"policy-{index}.zip", device="cpu")
    x, _ = env.reset(seed=7)
    b, h = env.body, env.h
    peak = 0.0
    actions = []
    for t in range(b.horizon):
        if t % hold == 0:
            if rich:
                q = 10 * ((b.fk.qpos[h.position] - env.prior["q0"]) / h.span)
                v = 10 * (b.fk.qvel[h.speed] * 0.1 / h.span)
                x = np.concatenate([x, q.clip(-5, 5), v.clip(-5, 5)]).astype(np.float32)
            a, _ = model.predict(x, deterministic=True)
            actions.append(a)
            u = (a * scale + center).clip(-1, 1)
        x, _, end, cut, info = env.step(u)
        if info["valid_transition"]:
            peak = max(peak, env.drop)
        if end or cut:
            break
    env.close()
    result = {
        "arm": folder.name,
        "index": index,
        "steps": t + 1,
        "peak_mm": 1000 * float(peak),
        "success": bool(info["success"]),
        "valid": bool(info["valid_transition"]),
        "shallow": shallow,
    }
    path = folder / f"clean-{index}.npz"
    if path.exists() and not shallow:
        with np.load(path) as rows:
            ref = rows["actions"]
        result["same_length"] = len(ref) == len(actions)
        if result["same_length"]:
            result["max_action_error"] = float(np.abs(ref - actions).max())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("decoder", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--shallow", action="store_true")
    torch.set_num_threads(1)
    print(json.dumps(replay(**vars(p.parse_args()))))
