"""Local equal-physics comparison of exploration laws on the tracking expert.

Use the main rollout, PPO and native evaluator. Each arm starts from the same
random network. Use one native lane at a time to charge exact 10 ms intervals.
The final incomplete action gets no synthetic reward. If it hits a genuine
failure within budget the production rollout includes it normally.
"""

import argparse
import os
from pathlib import Path

from motionlab.experiments.tracking import arguments, settings
from .._shared.timed_tracking import BudgetEnd, BudgetWorld, pack, run_arm as run_budget
from .screen import LIBRARY, DONOR, describe

__all__ = ["BudgetEnd", "BudgetWorld", "pack", "run_arm", "ARMS"]

# Standard deviation, variance share, shared-vector period, center decoder rows.
ARMS = {
    "A": (0.02, 0.0, 1, False),
    "B": (0.10, 0.0, 1, False),
    "C": (0.10, 0.5, 1, False),
    "D": (0.10, 0.5, 4, False),
    "E": (0.10, 0.5, 1, True),
    "F": (0.10, 0.5, 4, True),
}


def options(label, seed, out, updates, epochs):
    parser = argparse.ArgumentParser()
    arguments(parser)
    sigma, share, period, center = ARMS[label]
    cmd = [
        str(LIBRARY),
        str(out),
        "--updates",
        str(updates),
        "--seed",
        str(seed),
        "--sigma",
        str(sigma),
        "--no-adaptive",
        "--epochs",
        str(epochs),
        "--horizon",
        "4",
        "--threads",
        "1",
        "--device",
        "native",
    ]
    if share:
        cmd.extend(["--lattice-share", str(share), "--lattice-period", str(period)])
        if center:
            cmd.append("--lattice-center")
    return settings(parser.parse_args(cmd))


def run_arm(opts, out):
    args = options(opts.arm, opts.seed, out, opts.updates, opts.epochs)
    return run_budget(opts, out, args, LIBRARY, DONOR, describe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int)
    p.add_argument("--ticks", type=int, default=80)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    a = p.parse_args()
    if a.ticks < 8 or a.out is None:
        p.error("Provide an output directory and at least 8 ticks")
    run_arm(a, a.out)


if __name__ == "__main__":
    main()
