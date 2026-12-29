"""Score complete no-reset trials, with optional scalar re-execution for qualification."""

from pathlib import Path
import argparse
import time
import torch
from motionlab.data.artifacts import sha
from motionlab.evaluation.metrics import result, simulate
from motionlab.experiments.workspace import workdir
from motionlab.infra.decisions import native_trials
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from .batch import pool
from .evaluation import load, panel
from .motion import anatomy_metrics


def grade(m, trial, goal):
    row = anatomy_metrics(m, trial, result(m, trial, goal))
    if row["success"] and not row["atg_contact"]:
        row["first_failure"] = "未达双侧腿部接触"
    return row


def assessment(models, trials, tags, goal):
    return [
        dict(case=tag, **grade(m, r, goal))
        for m, r, tag in zip(models, trials, tags, strict=True)
    ]


def qualify(a, run):
    torch.set_num_threads(1)
    start = time.monotonic()
    actor, meta, family = load(a.weights, a.archive)
    if not family:
        raise ValueError("Need a conditional network for this comparison")
    if a.split not in ("train", "one", "blend", "wings", "dev", "far"):
        raise ValueError("Qualification must not use reserved subjects")
    tasks = panel(a.split, meta)
    models, states, tags, conditions = pool(
        a.web, a.archive, a.cache, tasks, meta["condition"]["pitch"], workers=a.prepare
    )
    from .technique import measurements

    conditions = measurements(actor, models, states, conditions)
    report = dict(
        checkpoint=sha(a.weights), cases=len(models), setup_s=time.monotonic() - start
    )
    print("prepared", report, flush=True)
    cols = []
    oracle = None
    for mode in a.modes:
        start = time.monotonic()
        if mode == "scalar":
            actor = actor.cpu()
            trials = []
            for m, x, c in zip(models, states, conditions, strict=True):
                trials.append(
                    simulate(m, x, actor.controller(c), meta["block"], meta["period"])
                )
            stats = dict(steps=sum(len(r["u"]) * 5 for r in trials))
        else:
            device = "cuda:0" if mode.startswith("gpu") else "cpu"
            act = Conditional(
                actor.to(device),
                conditions,
                project=StaticProduct if mode.endswith("cache") else None,
            )
            trials, stats = native_trials(
                models,
                states,
                act,
                block=meta["block"],
                period=meta["period"],
                workers=a.workers,
            )
        rows = assessment(models, trials, tags, meta["goal"])
        stats.update(
            total_s=time.monotonic() - start,
            success=sum(r["atg_contact"] for r in rows),
        )
        if oracle is None:
            oracle = rows, trials
        else:
            baseline, old = oracle
            stats["diff"] = {
                k: sum(p[k] != q[k] for p, q in zip(baseline, rows, strict=True))
                for k in (
                    "atg_contact",
                    "first_failure",
                    "attempt_ticks",
                    "uninterrupted_ticks",
                    "reached",
                )
            }

            def difference(field):
                return max(
                    float(
                        abs(
                            prev[field][: min(len(prev[field]), len(r[field]))]
                            - r[field][: min(len(prev[field]), len(r[field]))]
                        ).max()
                    )
                    for prev, r in zip(old, trials, strict=True)
                )

            stats["max_excitation_delta"] = difference("u")
            stats["max_state_delta"] = difference("states")
        report[mode] = stats
        cols.extend(dict(mode=mode, **r) for r in rows)
        print(mode, stats, flush=True)
        run.json("timing.json", report, replace=True)
    run.csv("evaluation.csv", cols)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "weights", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prepare", type=int, default=8)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["cpu", "cpu-cache", "gpu", "gpu-cache", "scalar"],
        default=["scalar", "gpu", "gpu-cache"],
    )
    p.add_argument("--split", default="one")
    args = p.parse_args()
    with workdir(args.out) as run:
        qualify(args, run)
