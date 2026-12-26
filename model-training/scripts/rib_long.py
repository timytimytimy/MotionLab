"""Probe full-length episodes with no policy update, no splicing of short successes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rib_native import RibTrial
from stable_baselines3 import PPO


def run(folder, posture):
    e = RibTrial(posture=posture, horizon=150)
    try:
        model = PPO(
            "MlpPolicy",
            e,
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            device="cpu",
            seed=7,
            policy_kwargs={"net_arch": [64, 64], "log_std_init": -3},
        )
        before = [p.detach().clone() for p in model.policy.parameters()]
        for mode in ("sample", "mean"):
            o, _ = e.reset(seed=7)
            states = [o]
            actions = []
            stable = 0
            longest = 0
            for i in range(150):
                a = model.predict(o, deterministic=mode == "mean")[0]
                o, _r, t, l, info = e.step(a)
                actions.append(a)
                states.append(o)
                stable += int(info.get("stable", False))
                longest = max(longest, e.lock)
                if t or l:
                    break
            if not (t or l):
                raise ValueError("open episode")
            summary = {
                "posture": posture,
                "mode": mode,
                "steps": i + 1,
                "stable": stable,
                "longest_ms": 10 * longest,
                "time_ms": e.session.clock.steps * 0.5,
                "valid_end": info["valid_transition"],
                "reason": info["reason"],
                "min_mm": e.session.clock.rib_gap.minimum.tolist(),
                "peak_N": max((x[3] for x in e.surface.rows), default=0),
            }
            key = posture + "-" + mode
            np.savez_compressed(folder / (key + ".npz"), obs=states, commands=actions)
            (folder / (key + ".json")).write_text(
                json.dumps(summary, allow_nan=False, indent=2) + "\n"
            )
            print(summary, flush=True)
        if not all(
            torch.equal(p, q)
            for p, q in zip(before, model.policy.parameters(), strict=True)
        ):
            raise ValueError("unexpected update")
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    opts = p.parse_args()
    opts.folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for posture in ("girdle", "source"):
        run(opts.folder, posture)
