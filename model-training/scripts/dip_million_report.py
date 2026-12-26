"""Summarize valid rollouts, optimizer coverage and held-out task outcomes."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch


def optimizer(path):
    with ZipFile(path) as z:
        size = json.loads(z.read("data"))["batch_size"]
        state = torch.load(
            z.open("policy.optimizer.pth"), map_location="cpu", weights_only=True
        )["state"]
    return size, int(next(iter(state.values()), {}).get("step", 0))


def summarize(folder):
    # SB3 shuffles once per epoch, without replacement, then stops before a
    # minibatch that breaches target KL. Revisits never add distinct samples.
    size, previous = optimizer(folder / "initial.zip")
    total = coverage = observed = invalid = updates = 0
    rounds = []
    for line in (folder / "updates.jsonl").read_text().splitlines():
        log = json.loads(line)
        k = log["round"]
        batch, steps = optimizer(folder / f"policy-{k}.zip")
        if batch != size or steps < previous:
            raise ValueError("inconsistent optimizer history")
        accepted = log["accepted"]
        total += accepted
        if total != log["trained"]:
            raise ValueError("inconsistent sample counter")
        distinct = min(accepted, batch * (steps - previous))
        coverage += distinct
        observed += log["sampled"]
        invalid += log["invalid_episodes"]
        updates += steps - previous
        rounds.append(
            {
                "round": k,
                "trained": total,
                "accepted": accepted,
                "recovered": sum(e[2] == "recovered" for e in log["results"]),
                "invalid": log["invalid_episodes"],
                "episodes": len(log["results"]),
                "gradients": steps - previous,
                "covered": distinct,
                "elapsed_s": round(log["total_s"], 2),
            }
        )
        previous = steps
    return {
        "reward": log["reward_mode"],
        "seed": log["optimizer_seed"],
        "batch_size": size,
        "sampled": observed,
        "valid_budget": total,
        "gradient_steps": updates,
        "distinct_used": coverage,
        "invalid": invalid,
        "rounds": rounds,
    }


def point(rows):
    groups = {}
    for r in rows:
        label = r["panel"]
        if label == "transfer":
            label = str(r["goal_mm"])
        if label == "paired":
            label = "positive" if r["force_N"] > 0 else "negative"
        groups.setdefault(label, []).append(r)

    def counts(label):
        sample = groups[label]
        return {
            "success": sum(r["success"] for r in sample),
            "invalid": sum(not r["valid"] for r in sample),
            "total": len(sample),
        }

    if len(groups["regression"]) != 7 or any(
        len(groups[s]) != 8 for s in ("positive", "negative")
    ):
        raise ValueError("incomplete evaluation panel")
    clean = [r for r in rows if not r["force_N"]]
    return {
        **{key: counts(key) for key in ("regression", "negative", "positive")},
        "clean": {
            str(r["goal_mm"]): {
                k: r[k]
                for k in ("peak_mm", "lock", "valid", "success", "steps", "reached")
            }
            for r in clean
        },
    }


def report(folders, evaluation):
    results = {}
    for folder in folders:
        arm = folder.name
        data = summarize(folder)
        data["evaluation"] = {}
        for step in [0] + [r["trained"] for r in data["rounds"]]:
            records = [
                r for r in evaluation if r["arm"] == arm and r["trained"] == step
            ]
            data["evaluation"][str(step)] = point(records)
        results[arm] = data
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.folders, json.loads(args.evaluation.read_text())),
            indent=2,
            allow_nan=False,
        )
    )
