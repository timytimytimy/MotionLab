"""Calibrate physical perturbation size without changing the actor or touching holdout."""

from pathlib import Path
import argparse
import hashlib
import time

import torch
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from motionlab.infra.warp import warp_scope
from .evaluation import load
from .policy_step import explore, synchronize
from .population import Population
from .rollout import Collector, tile, simulator
from .transfer_batch import balanced, basis, law


@torch.no_grad()
def run(a, session):
    torch.set_num_threads(1)
    start = time.perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    pop = Population(a.archive, a.web, a.cache)
    q, digests = basis(a.inputs, a.device)
    data = tile(pop.setup(balanced()), 4)
    models, starts, names, cond = data
    session.json(
        "protocol.json",
        dict(
            policy=sha(a.weights),
            sources=digests,
            seed=a.seed,
            names=names[: len(names) // 4],
            initial=hashlib.sha256(starts).hexdigest(),
            scales=a.scales,
            modes=a.modes,
        ),
    )
    with warp_scope(a.device):
        actor.to(a.device)
        initial = torch.as_tensor(starts, dtype=torch.float32, device=a.device)
        agent = Collector(actor, cond)
        sim = simulator(data, a.device, "overlap")
        try:
            agent.episode(sim, initial, cfg)
            t = synchronize()
            print("ready", len(starts), round(t - start, 3), flush=True)
            white = explore(cfg, len(starts), a.device, a.seed, models[0].nu)
            rows = []
            for mode, sigma in [("iid", 0.0)] + [
                (m, s) for s in a.scales for m in a.modes
            ]:
                before = synchronize()
                noise = law(q, mode).draw(white) * sigma
                measure, out, stats, dt, final = agent.episode(
                    sim, initial, cfg, noise=noise, record=True
                )
                active = dt > 0
                raw = torch.stack([r[2] for r in agent.series])
                diff = ((raw + noise[: len(raw)]).clamp(0, 1) - raw.clamp(0, 1))[
                    active[: len(raw)]
                ]
                hits = out["hit"].view(4, -1)
                depths = out["depth"].view(4, -1)
                if sigma == 0.0:
                    prior = hits[0].clone()
                row = dict(
                    mode=mode,
                    sigma=sigma,
                    rms=float(diff.square().mean().sqrt()),
                    hits=int(hits.sum()),
                    varied=int((hits.any(0) & ~hits.all(0)).sum()),
                    new_cases=int((hits.any(0) & ~prior).sum()),
                    reached=int((depths >= cfg["goal"]).sum()),
                    returned=int(out["returned"].sum()),
                    valid_s=float(out["valid"].float().mean()) / 100,
                    med_depth_std=float(depths.std(0).median()),
                    decisions=int(active.sum()),
                    steps=5 * stats["computed_ticks"],
                    seconds=synchronize() - before,
                )
                print(row, flush=True)
                rows.append(row)
                session.json("sweep.json", rows, replace=True)
            session.csv("amplitude.csv", rows)
        finally:
            sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "archive", "weights", "cache", "inputs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[0.0001, 0.0005, 0.001, 0.0025, 0.005],
    )
    p.add_argument("--modes", nargs="+", default=["iid", "both"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=7600)
    a = p.parse_args()
    with workdir(a.out) as session:
        run(a, session)
