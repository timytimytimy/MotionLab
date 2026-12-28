"""Experiment 08: sample first crossings under the unperturbed neural actor."""

import numpy as np
import torch

from motionlab.experiments.studies._shared.depth_search import (
    LEVELS,
    Descent,
    paired_search,
)
from motionlab.experiments.studies._shared.environment import Batch


def search_check(path, seed):
    from motionlab.body.physics import model
    from motionlab.experiments.studies._shared.network import Agent, synergy
    from motionlab.experiments.studies._shared.tracking import save

    raw = dict(np.load(path / "web.npz"))
    m = model()
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(path / "initial.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    approach = Descent(m, raw, seed)
    approach.scan(net)
    env = Batch(m, raw, seed, n=9)
    rows = []
    for level in LEVELS:
        for root in approach.roots[level]:
            goal = int(root.start["goal"])
            for result in paired_search(
                net, env, root, seed * 1000000 + goal * 1000 + level
            ):
                rows.append(
                    {
                        "seed": seed,
                        "goal_mm": goal,
                        "level": level,
                        "depth_mm": root.depth,
                        "down_mm_s": root.speed,
                        **result,
                    }
                )
    assert env.physical_steps == len(rows) * 9 * 32 * 5
    save(path / "search.csv", rows)
    print(seed, len(rows) // 6, "roots", env.physical_steps // 5, "branch steps")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    search_check(args.directory, args.seed)
