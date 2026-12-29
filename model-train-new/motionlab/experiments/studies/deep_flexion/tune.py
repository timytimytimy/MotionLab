"""Matched online trials on shared simulation infrastructure. One checkpoint family per run."""

import argparse
import gc
import hashlib
import time

import torch
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from .evaluation import load
from .fresh import policy_record, save
from .policy_step import configuration, explore, optim, report, synchronize
from .population import Population
from .rollout import Collector, simulator, tile, training


def verify(state):
    for name in ("command", "response"):
        if state[name].ndim != 2 or not torch.isfinite(state[name]).all():
            raise ValueError("Invalid record")
    if state["round"] != len(state["history"]) or state["schema"] != 1:
        raise ValueError("Incomplete training history")


def resume(path, profile, learner):
    state = torch.load(path, map_location="cpu", weights_only=True)
    verify(state)
    if state["settings"] != profile:
        raise ValueError("Base, training batch or configuration changed")
    with torch.no_grad():
        learner.command.copy_(state["command"])
        learner.response.copy_(state["response"])
    learner.restore(state["optimizer"])
    return state["history"]


def snapshot(run, history, settings, learner):
    return run.snapshot(
        len(history),
        dict(
            schema=1,
            round=len(history),
            history=history,
            settings=settings,
            command=learner.command.detach(),
            response=learner.response.detach(),
            optimizer=learner.state(),
        ),
        validate=verify,
        bound=96 * MIB,
    )


def train_arm(a, sim, batch, path, out, *, warm=False):
    t = time.perf_counter()
    actor, cfg, _ = load(path, a.archive)
    m, x, tags, c = batch
    from .technique import measurements

    c = measurements(actor, m, x, c)
    profile = dict(
        policy=sha(path),
        device=a.device,
        backend=a.backend,
        pitch=a.pitch,
        subjects=a.subjects,
        replicas=a.replicas,
        sigma=a.sigma,
        rate=a.rate,
        epochs=a.epochs,
        seed=a.seed,
        goal=cfg["goal"],
        period=cfg["period"],
        block=cfg["block"],
        initial=hashlib.sha256(x).hexdigest(),
        condition=hashlib.sha256(c).hexdigest(),
        names=tags[: len(tags) // a.replicas],
        lanes=len(tags),
        version=1,
        gaussian="raw-before-clamp",
        trainable=["nominal", "body.response"],
    )
    actor.to(a.device)
    collector = Collector(actor, c)
    learner = optim(actor, a)
    initial = torch.as_tensor(x, device=a.device, dtype=torch.float32)
    with workdir(out, peak=384 * MIB, resume=a.resume) as run:
        if a.resume:
            hist = resume(run.latest(), profile, learner)
        else:
            hist = []
            run.json("settings.json", profile)
        if len(hist) >= a.steps:
            raise ValueError(
                "Target update count must exceed the last completed update"
            )
        if warm:
            # Do not update a single parameter or statistic from discarded compilation samples.
            collector.episode(sim, initial, cfg)
        begin = synchronize()
        print(out.name, "ready", len(hist), round(begin - t, 2), flush=True)
        for k in range(len(hist) + 1, a.steps + 1):
            run.disk.check(128 * MIB)
            t0 = synchronize()
            seed = a.seed + 1009 * k
            noise = explore(cfg, len(m), a.device, seed, m[0].nu)
            sample = collector.episode(
                sim, initial, cfg, noise=a.sigma * noise, record=True
            )
            t1 = synchronize()
            data = report(*sample, cfg, learner, collector, noise)
            t2 = synchronize()
            data.update(
                round=k,
                seed=seed,
                attempts=len(m),
                simulation_s=t1 - t0,
                update_s=t2 - t1,
            )
            hist.append(data)
            run.json("curve.json", hist, replace=True)
            print(
                out.name,
                k,
                "attempts",
                len(m),
                "training hits",
                data["raw_hits"],
                "reached",
                data["reached"],
                "ticks",
                round(data["mean_duration"], 1),
                "kl",
                round(data["kl"], 5),
                "s",
                round(t2 - t0, 3),
                flush=True,
            )
            if k % a.snapshot == 0 or k == a.steps or k == 1:
                snapshot(run, hist, profile, learner)
            collector.reset()
            del sample, noise
        final = dict(profile, updates=a.steps)
        key = save(
            run, f"policy-{a.steps}.pt", policy_record(actor, dict(cfg, online=final))
        )
        stats = dict(
            checkpoint=key,
            preparation_s=begin - t,
            total_s=synchronize() - t,
            steps=a.steps,
            attempts=sum(d["attempts"] for d in hist),
            active_steps=5 * sum(d["active_ticks"] for d in hist),
            computed_steps=5 * sum(d["computed_ticks"] for d in hist),
            decisions=sum(d["decisions"] for d in hist),
            simulation_s=sum(d["simulation_s"] for d in hist),
            update_s=sum(d["update_s"] for d in hist),
            peak_bytes=torch.cuda.max_memory_allocated(),
            retired=run.index["removed"],
        )
        run.json(f"summary-{a.steps}.json", stats)
        print(out.name, stats, flush=True)


def main(a):
    from motionlab.infra.warp import warp_scope

    torch.set_num_threads(1)
    start = time.perf_counter()
    pop = Population(a.archive, a.web, a.cache)
    batch = tile(training(pop, a, count=a.subjects), a.replicas)
    print("start", len(batch[0]), "load", time.perf_counter() - start, flush=True)
    with warp_scope(a.device):
        sim = simulator(batch, a.device, a.backend)
        try:
            train_arm(a, sim, batch, a.weights, a.out, warm=True)
            for weights, out in a.also:
                gc.collect()
                train_arm(a, sim, batch, weights, out)
        finally:
            sim.close()
    print("finished", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    configuration(p)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--snapshot", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--also", action="append", nargs=2, type=Path, default=[])
    args = p.parse_args()
    if min(args.snapshot, args.steps, args.replicas) < 1:
        p.error("Invalid budget")
    main(args)
