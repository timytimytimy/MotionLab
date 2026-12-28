"""Check retention on the original 256 cases at intermediate training steps."""

import argparse
import csv
import time
from pathlib import Path

import torch

from motionlab.data.artifacts import sha, store
from motionlab.data.cohort import training
from motionlab.evaluation.native_eval import Evaluator

from .protocol import TARGET, inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[8, 4])
    a = p.parse_args()
    torch.set_num_threads(1)
    _, meta, _, kept = inputs()
    plan = training(meta["conditions"], 256)
    with Evaluator(
        Path("web"),
        plan,
        a.workers,
        cache=Path("reset"),
        batch_size=7,
        compile_rows=True,
    ) as engine:
        for name in a.arms:
            folder = Path("exp") / name
            for step in a.steps:
                label = "step" + str(step)
                weights = folder / (label + ".pt")
                while not weights.is_file():
                    if time.time() + 45 >= a.deadline:
                        raise TimeoutError(name)
                    time.sleep(1)
                if time.time() + 30 >= a.deadline:
                    raise TimeoutError(name)
                full, timing = engine.run(
                    name + "-" + label,
                    weights,
                    output=folder / ("retention-" + label + ".csv"),
                    reset=True,
                    native_group=True,
                    pack_rows=True,
                    balance=True,
                )
                hits = {r["case"] for r in full if r["success"]}
                control = folder / ("control-" + label + ".csv")
                if control.is_file():
                    with control.open() as f:
                        for row in csv.DictReader(f):
                            assert (row["case"] in hits) == bool(int(row["success"]))
                timing.update(
                    sha256=sha(weights),
                    retained=len(hits & kept),
                    lost=sorted(kept - hits),
                    new=sorted(hits - kept),
                )
                store(folder / ("audit-" + label + ".json"), timing)
                print(
                    name,
                    label,
                    len(hits),
                    len(hits & kept),
                    int(TARGET in hits),
                    round(timing["seconds"], 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
