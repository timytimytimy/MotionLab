"""Freeze the conditions before any no-exploration native score is opened."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.training.conditional_bc import assign_response
from .direct import Demonstrations, assess, read_actor, summarize, GOAL, PERIOD, BLOCK
from .evaluation import load
from .fresh import fit_new, teachers, policy_record, save
from .population import Population
from .sequence_cases import evaluation, digest
from .panels import bench
from .technique import Technique


def legacy_from_scratch(inputs, archive, data, seed, run):
    t = time.perf_counter()
    prior = teachers(inputs, archive)
    if (
        prior.info["inputs"] != data.meta["physical"]
        or prior.info["conditions"] != data.keys
        or digest(np.stack([u for _, _, u in prior.demos])) != data.meta["actions"]
        or digest(np.stack([x for _, x, _ in prior.demos])) != data.meta["states"]
    ):
        raise ValueError("The two architectures must train on identical inputs")
    t0 = time.perf_counter()
    net, cfg, codes = fit_new(prior, "cpu", seed)
    actor = Technique(net, prior.gate)
    modes = prior.bases[0].shape[-1]
    empty = np.zeros((len(codes), modes, net.body.response.shape[1] // modes))
    assign_response(net, codes, prior.bases, [empty] * len(prior.bases))
    t1 = time.perf_counter()
    stamp = save(run, "policy.pt", policy_record(actor, cfg))
    run.json(
        "config.json",
        dict(
            seed=seed,
            source=data.meta,
            fit_max=cfg["fit_max"],
            preparation_s=t0 - t,
            train_s=t1 - t0,
            policy=stamp,
            feedback=False,
        ),
    )
    return run.root / "policy.pt"


def legacy_eval(model, cfg, batch, name, workers, device="cpu"):
    if (cfg["goal"], cfg["period"], cfg["block"]) != (GOAL, PERIOD, BLOCK):
        raise ValueError("Different grading rule")
    roster = [
        dict(split=s, case=k, axis_r=c[4], axis_l=c[5], reset=digest(x))
        for s, k, c, x in zip(
            batch.split, batch.keys, batch.condition, batch.initial, strict=True
        )
    ]
    return bench(
        model,
        cfg,
        (batch.models, batch.initial, roster, batch.condition[:, :4]),
        workers=workers,
        shards=4,
        name=name,
        device=device,
    )


def panel(a, run):
    torch.set_num_threads(1)
    start = time.perf_counter()
    data = Demonstrations(a.data)
    pop = Population(a.archive, a.web, a.cache, min(8, a.workers))
    subjects = {k: evaluation(pop, k, data.keys, data.x) for k in a.splits}
    models = [(k, Path(p), "legacy") for k, p in a.legacy] + [
        (k, Path(p), "direct") for k, p in a.model
    ]
    if a.fit_legacy:
        if "holdout" in subjects:
            raise ValueError("Freeze the baselines before evaluation")
        models.append(
            (
                "legacy70",
                legacy_from_scratch(a.fit_legacy, a.archive, data, a.seed, run),
                "legacy",
            )
        )
    manifest = {k: dict(policy=sha(p), kind=kind) for k, p, kind in models}
    if not models or len(manifest) != len(models):
        raise ValueError("Need one unique name per policy")
    run.json(
        "protocol.json",
        dict(
            source=data.meta,
            policies=manifest,
            resets={s: digest(b.initial) for s, b in subjects.items()},
        ),
    )
    rows = []
    summary = {}
    for name, path, kind in models:
        if sha(path) != manifest[name]["policy"]:
            raise ValueError("Policy changed after freeze")
        if kind == "legacy":
            actor, cfg, _ = load(path, a.archive)
        else:
            actor = read_actor(path, data, "cpu")
        result = {}
        for split, batch in subjects.items():
            if kind == "legacy":
                rec, timing = legacy_eval(actor, cfg, batch, name, a.workers)
            else:
                rec, timing = assess(actor, batch, name=name, workers=a.workers)
            rows.extend(rec)
            groups = {}
            for label in dict.fromkeys(batch.split):
                groups[label] = summarize([r for r in rec if r["split"] == label])
            result[split] = dict(total=summarize(rec), groups=groups, timing=timing)
            print(name, split, result[split]["total"], flush=True)
        summary[name] = result
        del actor
    run.csv("evaluation.csv", rows)
    run.json(
        "summary.json",
        dict(
            assessments=summary,
            elapsed_s=time.perf_counter() - start,
            policy=manifest["legacy70"]["policy"] if a.fit_legacy else None,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "data", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--legacy", nargs=2, action="append", default=[])
    p.add_argument("--model", nargs=2, action="append", default=[])
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--fit-legacy", type=Path)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["dev", "saved", "ppo", "holdout"],
        default=["saved", "dev"],
    )
    a = p.parse_args()
    with workdir(a.out, peak=(512 if a.fit_legacy else 24) * MIB) as run:
        panel(a, run)
