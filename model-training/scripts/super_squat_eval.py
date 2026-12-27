"""Recheck standing starts in the upstream MuJoCo Warp environment."""

import argparse
import json
from pathlib import Path

import torch
from super_squat import TASK


def run(a):
    from muscle_supermimic.tasks.tracking.scripts.evaluate import build, evaluate

    torch.set_num_threads(1)
    torch.manual_seed(7)
    a.out.mkdir(parents=True, exist_ok=True)
    env, r = build(TASK, str(a.clips.resolve()), a.device)
    try:
        for path in a.weights:
            r.deployed.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["pi"]
            )
            report = evaluate(
                env,
                r,
                record=str(a.out / (path.stem + ".npz")),
                action_noise=0.0,
                seed=7,
            )
            (a.out / (path.stem + ".json")).write_text(json.dumps(report, indent=2))
            print(
                path.stem,
                report["norm_return"],
                report["n_failed"],
                report["per_clip"],
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clips", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("weights", nargs="+", type=Path)
    cli.add_argument("--device", default="cpu")
    run(cli.parse_args())
