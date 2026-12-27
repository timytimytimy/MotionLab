"""Matched PPO starts with or without state-dependent excitation labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from high_knee import check_model
from squat_distill import begin
from web_learn import Frozen, setup
from web_widths import LocalResidual, ResidualShepard, Shepard, rollout
from whole_body_ab import update


def initialize(policy, mode):
    if mode in ("residual", "local"):
        with torch.no_grad():
            policy.clone.copy_(policy.head.weight)
            policy.head.weight.zero_()
    elif mode == "initial":
        with torch.no_grad():
            weights = policy.head.weight
            weights.copy_(weights[:, :1].clone().expand_as(weights))
    elif mode != "bc":
        raise ValueError(mode)


def run(source, out, mode, seed, updates, pelvis_progress=False):
    ck = torch.load(source, weights_only=True, map_location="cpu")
    check_model(ck)
    if "decisions" in ck:
        raise ValueError("start from the original clone before PPO")
    if ck.get("conditioned") or ck.get("gaussian", True) or len(ck["tasks"]) != 1:
        raise ValueError("single-task Shepard checkpoint required")
    stance, goal = next(iter(ck["tasks"].items()))
    out.mkdir(parents=True, exist_ok=False)
    t = setup(goal, stance)
    try:
        np.testing.assert_array_equal(t.env.session.names, ck["names"])
        cls = {"local": LocalResidual, "residual": ResidualShepard}.get(mode, Shepard)
        p = cls(Frozen(t), ck["state"]["centers"], embedded=True)
        params = dict(ck["state"])
        if mode in ("residual", "local"):
            params["clone"] = p.clone
        p.load_state_dict(params)
        t.pelvis_progress = pelvis_progress
        initialize(p, mode)
        opt = torch.optim.Adam(
            [w for w in p.parameters() if w.requires_grad], lr=1e-5, eps=1e-5
        )
        rng = np.random.default_rng(seed)
        ep = None
        with (out / "updates.jsonl").open("x") as f:
            for epoch in range(updates):
                batches, rewards, finished = [], [], []
                while len(rewards) < 80:
                    if ep is None:
                        ep = begin(t, rng)
                    data, reason = ep.take(p, 80 - len(rewards))
                    batches.append(data)
                    rewards.extend(ep.rewards[-len(data[0]) :])
                    if reason:
                        name = f"train-{epoch}-{len(finished)}.npz"
                        finished.append(ep.report(reason, out / name))
                        ep = None
                before = p.head.weight.detach().clone()
                stats = update(p, opt, batches)
                record = {
                    "steps": (epoch + 1) * 80,
                    "reward": np.mean(rewards),
                    "episodes": finished,
                    "head_delta": (p.head.weight.detach() - before).norm().item(),
                    "kl": stats["kl"],
                    "log_error": stats["log_error"],
                }
                print(json.dumps(record), file=f, flush=True)
                print(json.dumps(record), flush=True)
                ck.update(
                    state=p.state_dict(),
                    start=mode,
                    pelvis_progress=pelvis_progress,
                    seed=seed,
                    decisions=record["steps"],
                )
                ck.pop("rmse", None)
                torch.save(ck, out / "bc.pt")
    finally:
        t.env.close()
    rollout(out, stance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["initial", "bc", "residual", "local"])
    parser.add_argument("--pelvis-progress", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--updates", type=int, default=4)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("positive update count required")
    run(**vars(args))
