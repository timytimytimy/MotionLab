"""From-standing paired evaluations for experiment 10. No reference or action noise."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.bilateral import SharedAgent
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.optim import assess
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import read_info, save, turn_rows
from motionlab.experiments.studies._shared.turns import (
    GOALS,
    SEEDS,
    measure,
    paired,
    response,
)
from motionlab.experiments.studies.skill.skill_plot import GROUPS, render


@torch.no_grad()
def evaluate(source, branch, out):
    out.mkdir(parents=True, exist_ok=True)
    m = model()
    curves, tests, probes, training = [], [], [], []
    knees = np.array([m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"])
    roots = [source / str(s) for s in SEEDS]
    for seed, root in zip(SEEDS, roots, strict=True):
        raw = dict(np.load(root / "web.npz"))
        stand = np.degrees(raw["stand"][knees])
        for arm in GROUPS:
            folder = root / arm
            info = read_info(root, arm)
            if (
                info["seed"],
                info["steps"],
                info["updates"],
                info["skill"],
                info["exploration"],
            ) != (seed, 40960, 32, arm, "independent"):
                raise ValueError(f"Unmatched run {folder}")
            net = Agent(synergy(m, raw["stand"]))
            if arm in "CD":
                net = SharedAgent(m, net)
            weights = torch.load(
                folder / "final.pt", map_location="cpu", weights_only=True
            )
            net.load_state_dict(weights)
            net.eval()
            if arm == "A":
                baseline = torch.load(
                    branch / str(seed) / "A/final.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                if not all(torch.equal(weights[k], v) for k, v in baseline.items()):
                    raise ValueError(
                        "A did not reproduce the original training baseline"
                    )
            for row in map(
                json.loads, (folder / "train.jsonl").read_text().splitlines()
            ):
                training.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        **{
                            k: row[k]
                            for k in (
                                "step",
                                "loss",
                                "actor_loss",
                                "critic_loss",
                                "pred_loss",
                                "intent_loss",
                                "reward",
                                "kl",
                                "applied_step_fraction",
                                "failures",
                                "partial_success",
                            )
                        },
                    }
                )
            for j in range(4, 33, 4):
                tag = "final" if j == 32 else f"step{j}"
                curves.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "steps": j * 1280,
                        "goal_mm": 160,
                        **measure(folder / f"{tag}.npz", stand, 160),
                    }
                )
            probes.extend(response(m, raw, net, seed, arm))
            for goal in GOALS:
                tag = f"{seed}_{arm}_{goal}"
                assess(net, m, raw, goal, out, tag)
                result = measure(out / f"{tag}.npz", stand, goal)
                if goal == 160 and any(result[k] != curves[-1][k] for k in result):
                    raise ValueError(
                        "Independent rerun disagreed with training evaluation"
                    )
                tests.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "steps": info["steps"],
                        "goal_mm": goal,
                        **result,
                    }
                )
    for key, rows in (
        ("training", training),
        ("curves", curves),
        ("standing", tests),
        ("pairs", list(paired(tests))),
        ("switch", probes),
        ("turns", list(turn_rows(roots, GROUPS))),
    ):
        save(out / f"skill-{key}.csv", rows)
    render(out, curves, tests)
    replay(
        [Attempt(out / f"7_{a}_60.npz", 60) for a in GROUPS],
        out,
        ("A 原网络原奖", "B 原网络新奖", "C 共享腿原奖", "D 共享腿新奖"),
        search=True,
        policy_comparison=True,
        caption="种子 7    /    从站立独立控制    /    虚线为目标深度    /    首次失稳时停帧    /    末帧保持仅供对照",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("branch", type=Path)
    p.add_argument("out", type=Path)
    torch.set_num_threads(1)
    evaluate(**vars(p.parse_args()))
