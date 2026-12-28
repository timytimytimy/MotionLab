"""Train an unclamped 354-excitation feedback distribution with the existing clipped PPO."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj, model
from motionlab.experiments.studies._shared.conditional import (
    REWARD_GROUPS,
    GoalBatch,
    audit,
    from_feedback,
    load_actor,
)
from motionlab.experiments.studies._shared.mix_plan import FEATURES, RECIPES
from motionlab.experiments.studies._shared.optim import collect, update
from motionlab.experiments.studies._shared.recipe import PulseNoise, sampler
from motionlab.infra.native_batch import _library


def train(
    web,
    weights,
    out,
    arm,
    seed,
    updates=24,
    n=24,
    horizon=64,
    threads=8,
    recipe="pulse",
    without=None,
):
    if threads:
        _library()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    goals = [120, 140, 160] if arm == "C" else [120]
    with np.load(web, allow_pickle=False) as file:
        data = dict(file)
    m = model()
    initial = stand_state(m, data)
    agent = from_feedback(weights, arm == "A")
    if arm == "A":
        # No learned action mean for the random arm, just the same starting activation.
        agent.body.bias.copy_(torch.tensor(initial[-354:], dtype=torch.float32))
    agent.train()
    opt = torch.optim.Adam(
        [
            {"params": agent.body.parameters(), "lr": 3e-6},
            {"params": agent.command.parameters(), "lr": 1e-4},
            {"params": [agent.log_std], "lr": 1e-4},
            {"params": agent.critic.parameters(), "lr": 3e-4},
        ],
        eps=1e-5,
    )
    rng = torch.Generator().manual_seed(seed + 13)
    if without and recipe != "pulse":
        raise ValueError("Remove one feature at a time from the complete recipe")
    drop = without if without in REWARD_GROUPS else None
    if without in FEATURES:
        recipe = "no_" + without
    if without == "pulse":
        recipe = "full"
    env = GoalBatch(m, data, goals, seed + 10, n, threads, recipe, drop)
    if without in FEATURES:
        noise = PulseNoise(m, RECIPES[recipe], seed + 107, n)
    else:
        noise = sampler(m, recipe, seed + 107, n)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "recipe": recipe,
                "without": without,
                "updates": updates,
                "lanes": n,
                "horizon": horizon,
                "goals": goals,
                "mujoco": mj.__version__,
                "start": weights.name,
                "threads": threads,
            },
            indent=2,
        )
    )
    start = time.monotonic()
    elapsed = 0.0
    try:
        for j in range(updates + 1):
            stats = {}
            if j:
                t = time.monotonic()
                batch, stats = collect(agent, env, horizon, rng, noise)
                stats.update(update(agent, opt, batch, None, False, rng))
                elapsed += time.monotonic() - t
            steps = env.physical_steps // 5
            assert steps == j * n * horizon
            row = dict(
                step=steps,
                update=j,
                train_s=elapsed,
                seconds=time.monotonic() - start,
                **stats,
            )
            if j in [0, 1, updates] or j % 8 == 0:
                path = out / f"{j}.pt"
                torch.save(agent.checkpoint(), path)
                check = load_actor(path)
                row["eval"] = [
                    audit(
                        m,
                        initial,
                        check,
                        g,
                        3 if j == updates or j == 0 and g == 120 else 1,
                        out=out / f"{g}.npz" if j == updates else None,
                    )
                    for g in goals
                ]
                print(
                    arm,
                    seed,
                    steps,
                    round(elapsed, 2),
                    [
                        (
                            r["goal"],
                            round(r["depth"], 3),
                            r["consecutive"],
                            r["valid_ms"],
                        )
                        for r in row["eval"]
                    ],
                    round(row.get("kl", 0), 5),
                    round(row.get("applied_step_fraction", 0), 4),
                    flush=True,
                )
            with open(out / "log.jsonl", "a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
    finally:
        if env.native is not None:
            env.native.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--arm", choices="ABC", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--updates", type=int, default=24)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--recipe", choices=RECIPES, default="pulse")
    p.add_argument("--without", choices=[*FEATURES, *REWARD_GROUPS, "pulse"])
    train(**vars(p.parse_args()))
