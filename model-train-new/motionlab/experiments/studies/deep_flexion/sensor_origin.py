"""Isolate the effect of observation origin in frozen native rollouts."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from motionlab.models import fit_origin, initial_shift
from .cohort import CHECK
from .evaluation import load
from .panels import bench, collect, summarize
from .population import Population
from .technique import measurements


def recenter(origin, mask=None):
    """Only the policy sees relative sensors. The simulator retains the raw state."""

    @torch.no_grad()
    def prepare(act, initial):
        motor = act.net
        body = motor.body
        indices = body.indices
        expected = origin + initial_shift(motor, act.code) * body.scale
        delta = torch.as_tensor(initial, device=expected.device)[:, indices] - expected
        if mask is not None:
            if (
                mask.dtype != torch.bool
                or mask.shape != indices.shape
                or not mask.any()
            ):
                raise ValueError("Invalid sensor group")
            delta = delta * mask
        if (
            not torch.isfinite(delta).all()
            or indices.unique().numel() != indices.numel()
        ):
            raise ValueError("Invalid reset offset")

        @torch.no_grad()
        def observe(obs):
            x = torch.as_tensor(obs, device=expected.device).clone()
            x[:, indices] -= delta
            return act(x)

        return observe

    return prepare


@torch.no_grad()
def check(a, run):
    torch.set_num_threads(1)
    t = perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    population = Population(a.archive, a.web, a.cache, workers=a.workers)
    splits = ["train", "rollin", "extended", *CHECK, "test", "outside"]
    batch = collect(population, cfg, splits, [25.0])
    models, x, rows, c = batch
    idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    if {rows[i]["case"] for i in idx} != set(cfg["conditions"]):
        raise ValueError("Origin fit requires the original demonstrations only")
    cond = measurements(actor, models, x, c)
    origin = fit_origin(
        actor.net, torch.as_tensor(x[idx]), actor.features(torch.as_tensor(cond[idx]))
    )
    protocol = dict(
        policy=sha(a.weights), count=len(x), fit=len(idx), setup_s=perf_counter() - t
    )
    run.json("protocol.json", protocol)
    print("prepared", protocol, flush=True)
    results = []
    modes = [("raw", None), ("origin", recenter(origin))]
    if a.separate:
        m = models[0]
        if x.shape[1] != m.nq + m.nv + m.na or m.na != m.nu:
            raise ValueError("Need qpos, qvel and muscle activation in this order")
        ix = actor.net.body.indices
        muscle = ix >= m.nq + m.nv
        if int(muscle.sum()) != m.na or not (ix == 2).any():
            raise ValueError("Unknown observation layout")
        modes = [
            ("kinematics", recenter(origin, ~muscle)),
            ("activation", recenter(origin, muscle)),
            ("height", recenter(origin, ix == 2)),
        ]
    for label, transformation in modes:
        stats, times = bench(
            actor,
            cfg,
            batch,
            workers=a.workers,
            device="cpu",
            name=label,
            chunk=96,
            shards=4,
            observe=transformation,
        )
        run.csv(label + ".csv", stats)
        summary = summarize(stats)
        results.append(dict(policy=label, timing=times, scores=summary))
        run.json("results.json", results, replace=True)
        print(
            label,
            round(times["seconds"], 2),
            [(r["split"], r["hits"], r["n"]) for r in summary],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("web", "archive", "weights", "cache", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--separate",
        action="store_true",
        help="Partition kinematics from muscle activation, then isolate root height",
    )
    a = p.parse_args()
    with workdir(a.out) as run:
        check(a, run)
