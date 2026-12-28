"""Independent from-standing tests for a frozen, learned excitation network.

No demonstrations, action traces, reference or search code are invoked in the
policy. A noise test changes the delivered stimulation, never the body state.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import model
from motionlab.evaluation import motor_noise
from motionlab.evaluation.replay import write_csv
from motionlab.experiments.studies._shared.trials import assess

__all__ = ["assess", "main", "motor_noise"]


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("web", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument(
        "--precisions",
        nargs="+",
        choices=["float64", "float32"],
        default=["float64", "float32"],
    )
    p.add_argument("--levels", nargs="+", type=float, default=[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42, 73, 101])
    p.add_argument("--save", action="store_true")
    p.add_argument("--save-noisy", action="store_true")
    p.add_argument("--repetitions", type=int)
    args = p.parse_args()
    m = model()
    with np.load(args.web, allow_pickle=False) as data:
        x = stand_state(m, data)
    rows = []
    for path in args.paths:
        rows.extend(
            assess(
                m,
                x,
                path,
                args.precisions,
                args.levels,
                args.seeds,
                args.save,
                args.repetitions,
                args.save_noisy,
            )
        )
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
