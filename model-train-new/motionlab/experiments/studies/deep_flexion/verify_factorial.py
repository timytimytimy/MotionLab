"""Verify actual restarts and measure how far the actor moved on matched F6 visits."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from motionlab.infra.decisions import native_trials
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from motionlab.training.motor_ppo import MotorPPO
from .closure import assessment
from .evaluation import load
from .population import Population
from .technique import measurements, Technique
from .transfer_batch import balanced, checked


def identical(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(
            identical(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def restore(folder, base, source):
    def read(name):
        return json.loads((folder / name).read_text())

    cfg = read("config.json")
    if cfg["base"] != source or (folder / ".active").exists():
        raise ValueError("Unknown input or incomplete run")
    saved = read("rolling.json")["saved"]
    for entry in saved:
        if (
            entry["name"] != f'resume-{entry["step"]:09}.pt'
            or sha(folder / entry["name"]) != entry["sha256"]
        ):
            raise ValueError("Changed checkpoint")
    item = saved[-1]
    n = item["step"]
    what = "policy.pt" if n == 16 else f"step{n}.pt"
    final = folder / what
    summary = read("summary.json" if n == 16 else f"summary-{n}.json")
    if sha(final) != summary["policy"] or n != summary["steps"]:
        raise ValueError("Different inference checkpoint")
    record = torch.load(folder / item["name"], weights_only=True, map_location="cpu")
    checked(record)
    if (
        record["config"] != cfg
        or record["curve"] != read("curve.json")
        or record["round"] != n
    ):
        raise ValueError("Wrong resumption point")
    learner = MotorPPO(
        deepcopy(base),
        **{
            k: cfg[k]
            for k in ("scope", "replicas", "seed", "rate", "epochs", "kl", "horizon")
        },
    )
    learner.restore(record["optimizer"])
    actor = learner.replay.actor
    other, meta = Technique.restore(
        torch.load(final, weights_only=True, map_location="cpu")
    )
    if not (
        identical(actor.state_dict(), other.state_dict())
        and identical(learner.state(), record["optimizer"])
        and meta["online"] == dict(cfg, updates=n)
    ):
        raise ValueError("Resume and inference differ")
    return (
        actor,
        cfg,
        dict(
            name=folder.name,
            digest=summary["policy"],
            resume=item["sha256"],
            round=n,
            groups=len(cfg["trainable"]),
            steps=summary["epochs_accepted"],
        ),
    )


@torch.no_grad()
def verify(a, run):
    torch.set_num_threads(1)
    t = perf_counter()
    base, meta, _ = load(a.weights, a.archive)
    digest = sha(a.weights)
    m, x, tags, c = Population(a.archive, a.web, a.cache, workers=4).setup(balanced())
    cond = measurements(base, m, x, c)
    act = Conditional(base, cond, project=StaticProduct)
    observations = []

    def capture(obs):
        observations.append(obs.copy())
        return act(obs)

    block = meta["block"]
    trials, stats = native_trials(
        m, x, capture, workers=4, shards=4, period=meta["period"], block=block
    )
    grades = assessment(m, trials, tags, meta["goal"])
    ticks = np.arange(len(observations))[:, None] * block
    active = ticks <= np.array([r["uninterrupted_ticks"] for r in grades])
    active &= ticks < np.array([len(r["u"]) for r in trials])
    if not active[0].all():
        raise ValueError("Missing reset")

    def replay(actor):
        policy = Conditional(actor, cond, project=StaticProduct)
        return np.stack([policy(obs) for obs in observations])

    u0 = replay(base)
    for i, r in enumerate(trials):
        ref = r["u"][::block]
        if not np.array_equal(u0[: len(ref), i], ref):
            raise ValueError("Initial policy replay mismatch")
    run.json(
        "protocol.json",
        dict(
            source=digest,
            seconds=perf_counter() - t,
            rollout=stats,
            cases=len(x),
            successes=sum(g["atg_contact"] for g in grades),
        ),
    )
    checks = []
    for name in a.arms:
        start = perf_counter()
        actor, cfg, entry = restore(a.root / name, base, digest)
        if cfg["names"] != tags:
            raise ValueError("Evaluation ordering drift")
        if entry["round"] == 16:
            delta = replay(actor) - u0
            error = (delta**2).mean(-1)
            entry["rms"] = float(error[active].mean() ** 0.5)
            entry["start_rms"] = float(error[0].mean() ** 0.5)
            entry["max_abs"] = float(abs(delta[active]).max())
            entry["rms_per_sigma"] = entry["rms"] / cfg["sigma"]
            entry["decisions"] = int(active.sum())
            entry["start_by_case"] = {
                tag: float(v**0.5) for tag, v in zip(tags, error[0], strict=True)
            }
        entry["elapsed"] = perf_counter() - start
        checks.append(entry)
        run.json("checked.json", checks, replace=True)
        print(
            name,
            entry["round"],
            entry["steps"],
            round(entry["elapsed"], 2),
            entry.get("rms"),
            flush=True,
        )
        del actor


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "weights", "cache", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    a = p.parse_args()
    with workdir(a.out) as run:
        verify(a, run)
