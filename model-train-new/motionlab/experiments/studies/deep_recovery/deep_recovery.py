"""Reproduce the 400 mm body-feedback study from a verified motion.

All arms share the two physical student datasets. No trajectories are used
during independent assessment. Never mix incomplete runs with fresh results.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import model
from motionlab.data.corrections import collect_visits
from motionlab.data.feedback import collect, train
from motionlab.evaluation.replay import cycles, write_csv
from motionlab.experiments.studies._shared.comparisons import (
    HELD,
    PILOT,
    SIGNALS,
    recovery,
)
from motionlab.experiments.studies._shared.trials import assess


def setting(reports):
    if not reports or not all(
        r["pass"] and r["hips_below_knees"] and r["goal_mm"] == 400 for r in reports
    ):
        raise ValueError(
            "Require a complete 400 mm squat with both hips below knees on every rep"
        )
    if len(reports) > 3:
        raise ValueError("Study covers one to three repetitions")
    return {"width": (192, 384, 512)[len(reports) - 1], "joint_code": len(reports) > 1}


def study(web, episode, out, threads=4):
    m = model()
    with np.load(web, allow_pickle=False) as f:
        x = stand_state(m, f)
    with np.load(episode, allow_pickle=False) as f:
        tape = dict(f)
    options = setting(cycles(m, tape, 400))
    out.mkdir(exist_ok=False, parents=True)
    folder = out / "interior"
    collect(m, x, tape, 4, 5, 0.001, threads, folder, goal=400.0, interior=True)
    visits = []

    def fit(path, modes, **extras):
        train(
            m,
            x,
            folder,
            path,
            modes,
            visits=visits,
            adapt_encoder=bool(visits),
            adapt_transition=bool(visits),
            **options,
            **extras,
        )

    for actor, batch, seed, low, high in [
        ("plain", "visits", 239, 1e-5, 1e-3),
        ("round1", "visits2", 541, 1e-4, 2e-3),
    ]:
        fit(out / actor, ["encoded"])
        source = out / actor / "encoded" / "policy.pt"
        collect_visits(
            m,
            x,
            folder,
            source,
            out / batch,
            threads=threads,
            seed=seed,
            low=low,
            high=high,
        )
        visits.append(out / batch)

    def evaluate(path, mode, levels, seeds, save=False):
        return assess(m, x, path / mode, ["float32"], levels, seeds, save=save)

    held = []
    for seed in (7, 19, 42):
        for group in SIGNALS:
            dst = out / f"signal{seed}" / group
            fit(
                dst,
                ["encoded", "encoded_flat"],
                seed=seed,
                predictive=True,
                residual_forecast=group != "direct",
                robust_forecast=group == "robust",
            )
            if seed == 7:
                first = evaluate(dst, "encoded", [0.0, 0.001, 0.0015], PILOT, True)
                write_csv(dst / "score.csv", first)
            rows = evaluate(dst, "encoded", [0.0, 0.0015], HELD, seed != 7)
            if seed == 7:
                held.extend(rows)
            else:
                write_csv(dst / "score.csv", rows)
            write_csv(dst / "flat.csv", evaluate(dst, "encoded_flat", [0.0], [0]))
        if seed == 7:
            write_csv(out / "held7.csv", held)
    recovery(out, out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "episode", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--threads", type=int, default=4)
    study(**vars(p.parse_args()))
