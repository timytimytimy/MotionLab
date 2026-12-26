"""Reject an actual invalid candidate before SB3 adds it to an on-policy buffer."""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from dip_intent import IntentEnv
from squat_ppo import sample
from stable_baselines3 import PPO


def verify(folder, ms):
    label = "free" + str(ms)
    snapshot = json.loads((folder / (label + ".checkpoint")).read_text())
    with np.load(folder / (label + ".npz")) as z:
        action = float(z["request"])
        expected = int(z["step"]) - 1

    class Boundary(IntentEnv):
        def reset(self, *, seed=None, options=None):
            return super().reset(seed=seed, options={"checkpoint": snapshot})

    env = Boundary(ms=ms, task="shallow")
    try:
        torch.set_num_threads(1)
        model = PPO("MlpPolicy", env, n_steps=2, batch_size=2, seed=7, device="cpu")
        before = [p.detach().clone() for p in model.policy.parameters()]
        forward = model.policy.forward

        # Replay a known request, never train on it or label it a learned action.
        def forced(obs, *args, **kw):
            a, v, l = forward(obs, *args, **kw)
            return torch.full_like(a, action), v, l

        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            path = Path(tmp) / "guard.npz"
            with patch.object(model.policy, "forward", forced):
                try:
                    sample(model, path, "girdle", "rejected-replay")
                except RuntimeError as ex:
                    if (
                        str(ex)
                        != f"step 1 substep {expected} invalid predicted shoulder gap"
                    ):
                        raise
                else:
                    raise ValueError("bad sample accepted")
            with np.load(path.with_suffix(".rejected.npz")) as z:
                np.testing.assert_array_equal(z["commands"], [[[action]]])
                if int(z["substep"]) != expected:
                    raise ValueError("substep")
            if (
                path.exists()
                or model.rollout_buffer.pos != 0
                or model.rollout_buffer.full
            ):
                raise ValueError("buffer")
        if not all(
            torch.equal(p, q)
            for p, q in zip(before, model.policy.parameters(), strict=True)
        ):
            raise ValueError("update")
        return {
            "ms": ms,
            "replayed_actions": 1,
            "accepted": 0,
            "substep": expected,
            "buffer_pos": model.rollout_buffer.pos,
            "params_equal": True,
        }
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    rows = [verify(folder, ms) for ms in (0.5, 0.25)]
    print(rows)
    (folder / "guard.json").write_text(json.dumps(rows) + "\n")
