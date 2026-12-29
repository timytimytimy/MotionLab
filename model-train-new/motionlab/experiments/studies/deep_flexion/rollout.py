"""Qualification and training share the same strict physical sampling path."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.infra.decisions import native_trials
from motionlab.infra.episodes import batch_rollout, mask_prefix
from motionlab.infra.forks import cuda_world
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from motionlab.tasks.squat import credit, strict_terminal
from motionlab.experiments.workspace import workdir
from .closure import assessment
from .evaluation import load
from .cohort import groups
from .population import Population


def training(pop, a, *, count=8):
    # Preserve the same subjects and condition sequence for every candidate.
    return pop.setup(groups("rollin")[:count], pitch=a.pitch)


def tile(batch, k):
    m, x, tags, c = batch
    if k < 1:
        raise ValueError("Empty batch")
    return m * k, np.tile(x, (k, 1)), tags * k, np.tile(c, (k, 1))


def simulator(batch, device, backend):
    if backend not in ("standard", "fused", "overlap"):
        raise ValueError("Unknown backend")
    models, x, _, _ = batch
    return cuda_world(
        models,
        x,
        device,
        optimized=backend != "standard",
        terminal=strict_terminal,
        concurrent=backend == "overlap",
    )


class Collector:
    def __init__(self, actor, cond):
        self.act = Conditional(actor, cond, project=StaticProduct)
        self.device = self.act.code.device

    def reset(self, noise=None, record=False):
        self.act.memory = None
        self.noise = noise
        self.series = []
        self.record = record

    def decide(self, state, i):
        h, x, raw, axes = self.act.advance(state, details="factors")
        if self.record:
            self.series.append((h, x, raw, axes))
        if self.noise is not None:
            raw = raw + self.noise[i]
        return raw.clamp(0.0, 1.0)

    @torch.no_grad()
    def episode(self, env, initial, cfg, *, noise=None, record=False):
        self.reset(noise, record)
        measure, stats = batch_rollout(
            env, initial, self.decide, cfg["block"], cfg["period"]
        )
        result = credit(measure, cfg["goal"])
        duration, final = mask_prefix(result["valid"], cfg["period"], cfg["block"])
        if (
            not torch.isfinite(measure).all()
            or int((duration * cfg["block"]).sum()) != stats["active_ticks"]
        ):
            raise ValueError("Unexpected padding after a terminal action")
        return measure, result, stats, duration, final


def qualify(a, run):
    from motionlab.infra.warp import warp_scope

    torch.set_num_threads(1)
    now = time.perf_counter
    t = now()
    pop = Population(a.archive, a.web, a.cache)
    actor, cfg, _ = load(a.weights, a.archive)
    batch = training(pop, a, count=a.subjects)
    m, x, tags, c = batch
    from .technique import measurements

    c = measurements(actor, m, x, c)
    batch = (m, x, tags, c)
    report = dict(load_s=now() - t, policy=sha(a.weights), lanes=len(tags) * a.replicas)
    agent = Conditional(actor.to(a.device), c, project=StaticProduct)
    trials, time0 = native_trials(
        m, x, agent, block=cfg["block"], period=cfg["period"], workers=20
    )
    ref = assessment(m, trials, tags, cfg["goal"])
    rows = []
    report["native"] = dict(**time0, success=sum(r["atg_contact"] for r in ref))
    print("native", report, flush=True)
    with warp_scope(a.device):
        batch = tile(batch, a.replicas)
        scanner = Collector(actor, batch[3])
        initial = torch.as_tensor(batch[1], device=a.device, dtype=torch.float32)
        for backend in a.backends:
            setup = now()
            sim = simulator(batch, a.device, backend)
            data = []
            try:
                for rep in range(1 + a.repeats):
                    torch.cuda.synchronize()
                    start = now()
                    metrics, out, stats, dt, term = scanner.episode(sim, initial, cfg)
                    torch.cuda.synchronize()
                    seconds = now() - start
                    info = dict(
                        step=rep, seconds=seconds, hit=int(out["hit"].sum()), **stats
                    )
                    v = out["valid"].cpu().numpy()
                    peak = out["depth"].cpu().numpy()
                    hit = out["hit"].cpu().numpy()
                    full = []
                    for j, tag in enumerate(batch[2]):
                        base = ref[j % len(ref)]
                        full.append(
                            dict(
                                backend=backend,
                                case=tag,
                                lane=j,
                                ticks=int(v[j]),
                                physical_ticks=base["uninterrupted_ticks"],
                                depth_mm=float(peak[j]),
                                physical_mm=base["physical_prefix_peak_mm"],
                                hit=int(hit[j]),
                                native=int(base["atg_contact"]),
                            )
                        )
                    info["different"] = sum(q["hit"] != q["native"] for q in full)
                    info["max_ticks_delta"] = max(
                        abs(q["ticks"] - q["physical_ticks"]) for q in full
                    )
                    print(backend, info, flush=True)
                    if rep == 0:
                        cold = now() - setup
                        rows.extend(full)
                    data.append(info)
            finally:
                sim.close()
            report[backend] = dict(
                cold_s=cold,
                runs=data,
                hot_s=float(np.mean([q["seconds"] for q in data[1:]])),
            )
            run.json("timing.json", report, replace=True)
            run.csv(backend + ".csv", full)
        report["elapsed"] = now() - t
        run.json("timing.json", report, replace=True)
        run.csv("comparison.csv", rows)


def common(p):
    for key in ("web", "archive", "weights", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--subjects", type=int, default=8, choices=range(1, 25))
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--pitch", type=float, default=25.0)
    p.add_argument("--device", default="cuda:0")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--backends", nargs="+", default=["standard", "fused", "overlap"])
    a = p.parse_args()
    with workdir(a.out) as run:
        qualify(a, run)
