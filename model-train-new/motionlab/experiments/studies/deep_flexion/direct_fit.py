"""End-to-end imitation. Data splits, not physical rules, live in this experiment."""

import argparse
from pathlib import Path
from copy import copy
import json
from time import perf_counter

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.training.sequences import fit_step, validate_actor
from .direct import Demonstrations, assess, publish, read_actor, summarize
from .population import Population
from .sequence_cases import evaluation


def subset(tags, n):
    # A deterministic nested subset with all training stances. No development scores.
    if not 1 <= n <= len(tags):
        raise ValueError("Invalid training subset")
    buckets = {}
    for k, t in enumerate(tags):
        buckets.setdefault(t.split("-")[0], []).append(k)
    order = [
        g[i]
        for i in range(max(map(len, buckets.values())))
        for g in buckets.values()
        if i < len(g)
    ]
    return np.array(order[:n])


def tick(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def curve_file(run, curve):
    out = "".join(json.dumps(x, allow_nan=False) + "\n" for x in curve).encode()
    run.disk.publish("curve.jsonl", len(out), lambda f: f.write(out), replace=True)


def expanded(source, pop, folders):
    """Use only registered, physically certified examples from training bodies."""
    from .refit import read_batches
    from .sequence_cases import digest, prospective
    from .cohort import CHECK, BLIND, groups
    from motionlab.body.subjects import Shape

    cfg = dict(inputs=source.meta["physical"], sources=source.meta["sources"])
    records, hashes = read_batches(folders, cfg)
    if not records:
        raise ValueError("No additional training rows")
    _, keys, angles, features, x, u = zip(*records, strict=True)
    blocked = {s for name in CHECK + BLIND for s, _ in groups(name)}
    blocked.update(s for s, _ in prospective())
    shapes = [Shape(*map(float, k.split("-")[1:])) for k in keys]
    if set(shapes) & blocked or set(source.keys) & set(keys):
        raise ValueError("Overlapping training cohort")
    x, u = np.stack(x), np.stack(u)
    b = evaluation(pop, "saved", keys, x)
    if (
        not np.isfinite(x).all()
        or not (0 <= u.min() <= u.max() <= 1)
        or not np.allclose(
            b.condition[:, :4], np.asarray(features)[:, :4], atol=1e-9, rtol=0
        )
        or not np.allclose(
            b.condition[:, 4:].mean(-1), np.asarray(features)[:, 4], atol=1e-9, rtol=0
        )
    ):
        raise ValueError("Inconsistent training sensors or excitation")
    new = copy(source)
    new.keys = source.keys + [f"{k}@{a:g}" for k, a in zip(keys, angles, strict=True)]
    new.x = np.concatenate((source.x, x))
    new.u = np.concatenate((source.u, u))
    new.c = np.concatenate((source.c, b.condition))
    new.meta = dict(
        source.meta,
        additional=dict(
            tags=new.keys[len(source.keys) :],
            states=digest(x),
            actions=digest(u),
            conditions=digest(b.condition),
            shards=hashes,
        ),
    )
    return new


def execute(a, run):
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    canonical = Demonstrations(a.data)
    pop = Population(a.archive, a.web, a.cache)
    data = expanded(canonical, pop, a.extend) if a.extend else canonical
    order = subset(data.keys, a.count if a.count else len(data.keys))
    dev = a.device
    start = tick(dev)
    actor = data.random(a.seed, order, a.kind, body=pop.default).to(dev)
    if a.extend:
        actor.additional = data.meta["additional"]
    optimizer = torch.optim.Adam(
        actor.parameters(), lr=a.rate, eps=1e-9, fused=torch.device(dev).type == "cuda"
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, a.steps, eta_min=a.rate * 0.002
    )
    pool = data.pool(actor, population=pop)
    sampling = torch.Generator(device=dev).manual_seed(a.seed + 1)
    ids = torch.as_tensor(order, device=dev)
    training = pool.select(ids)
    cfg = dict(
        training=[data.keys[i] for i in order],
        source=data.meta,
        device=dev,
        kind=actor.architecture,
        **(dict(mode=a.kind) if a.kind != "gru" else {}),
        parameters=sum(p.numel() for p in actor.parameters()),
        seed=a.seed,
        steps=a.steps,
        batch=a.batch,
        rate=a.rate,
        objective="sequence mse",
        initial="random",
        precision="fp32",
        draw="uniform with replacement",
    )
    curve = []
    first = 0
    if a.resume:
        checkpoint = torch.load(run.latest(), weights_only=True, map_location="cpu")
        if cfg != checkpoint["config"]:
            raise ValueError("Not the same experiment")
        actor.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        sampling.set_state(checkpoint["rng"])
        curve = checkpoint["curve"]
        first = checkpoint["step"]
    else:
        run.json("config.json", cfg)

    def check(rec):
        if rec["config"] != cfg or not all(
            torch.equal(x.cpu(), rec["model"][k]) for k, x in actor.state_dict().items()
        ):
            raise ValueError("Training checkpoint did not round trip")

    elapsed = curve[-1]["training_s"] if curve else 0
    segment = tick(dev)
    for step in range(first + 1, a.steps + 1):
        chosen = ids[
            torch.randint(len(order), (a.batch,), device=dev, generator=sampling)
        ]
        loss = fit_step(actor, optimizer, pool.select(chosen))
        scheduler.step()
        if step % 200 == 0 or step in (1, 50, a.steps):
            elapsed += tick(dev) - segment
            row = dict(
                step=step,
                loss=float(loss),
                training_s=elapsed,
                **validate_actor(actor, training),
            )
            print(row, flush=True)
            curve.append(row)
            curve_file(run, curve)
            if step % 1000 == 0 or step == a.steps:
                rec = dict(
                    step=step,
                    model=actor.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=sampling.get_state(),
                    config=cfg,
                    curve=curve,
                )
                run.snapshot(step, rec, bound=48 * MIB, validate=check)
            segment = tick(dev)
    h = (
        publish(run, actor, data, "policy.pt")
        if not (run.root / "policy.pt").exists()
        else sha(run.root / "policy.pt")
    )
    restored = read_actor(run.root / "policy.pt", data, "cpu")
    if not all(
        torch.equal(x.cpu(), restored.state_dict()[k])
        for k, x in actor.state_dict().items()
    ):
        raise ValueError("Published different actor")
    fit_time = tick(dev) - start
    summary = dict(
        policy=h,
        train_s=elapsed,
        fit_wall_s=fit_time,
        peak_mib=torch.cuda.max_memory_allocated() / MIB
        if dev.startswith("cuda")
        else 0,
        n=len(order),
        steps=a.steps,
        seed=a.seed,
        last=curve[-1],
    )
    records = []
    for label in ("saved", "dev"):
        cases = evaluation(pop, label, canonical.keys, canonical.x)
        rows, t = assess(restored, cases, name="bc", workers=a.workers)
        if label == "saved":
            for i, row in enumerate(rows):
                row["fitted"] = int(i in order)
        records.extend(rows)
        summary[label] = dict(**summarize(rows), **t)
        print(label, summary[label], flush=True)
    summary["elapsed_s"] = tick(dev) - start
    run.csv("evaluation.csv", records)
    run.json("summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "data", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--kind",
        choices=[
            "gru",
            "single",
            "history",
            "observations",
            "body",
            "body-no-action",
            "body-full",
        ],
        default="gru",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--count", type=int)
    p.add_argument("--extend", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.steps, a.batch, a.rate) <= 0:
        p.error("Training steps, batch and rate must be positive")
    peak = 160 if a.kind.startswith("body") else 100
    with workdir(a.out, peak=peak * MIB, resume=a.resume) as run:
        execute(a, run)
