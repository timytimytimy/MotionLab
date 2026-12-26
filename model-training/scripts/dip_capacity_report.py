"""Summarize paired runs, checking actual optimization and frozen inference."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO


def summary(folder, seed):
    for log in sorted(folder.glob("*/results.jsonl")):
        arm = log.parent
        previous = 0
        for line in log.read_text().splitlines():
            r = json.loads(line)
            j = r["index"]
            model = PPO.load(arm / f"policy-{j}.zip", device="cpu")
            steps = int(
                next(iter(model.policy.optimizer.state.values()), {}).get("step", 0)
            )
            if steps != previous:
                raise ValueError("checkpoint optimizer mismatch")
            with np.load(arm / f"clean-{j}.npz") as data:
                pred = model.predict(data["states"][:-1], deterministic=True)[0]
                np.testing.assert_allclose(pred, data["actions"], rtol=1e-4, atol=1e-5)
            new = r.get("adam", previous)
            used = r.get("used", 0)
            peak = r["peak"] or [""] * 3
            yield {
                "seed": seed,
                "arm": r["arm"],
                "before_round": j + 1,
                "decisions": used,
                "unique": min(used, (new - previous) * model.batch_size),
                "updates": new - previous,
                "frames": r["frames"],
                "valid": r["valid"],
                "train_wins": r["wins"],
                "median": peak[0],
                "p95": peak[1],
                "maximum": peak[2],
                "clean_mm": r["test"][0]["peak_mm"],
                "valid_tests": sum(t["valid"] for t in r["test"]),
                "recoveries": sum(t["success"] for t in r["test"]),
                "shallow_mm": r["shallow"]["peak_mm"],
                "shallow_win": int(r["shallow"]["success"]),
            }
            previous = new


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="SEED=folder")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for item in args.runs:
        seed, folder = item.split("=", 1)
        rows.extend(summary(Path(folder), int(seed)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
