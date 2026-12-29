"""Time and train the live recurrent muscle readouts on strict episodes."""

import argparse
from copy import deepcopy
import time

import torch
from motionlab.experiments.workspace import workdir, MIB
from motionlab.data.artifacts import sha
from motionlab.training.readout_ppo import ReadoutPPO
from motionlab.tasks.squat import temporal_credit
from .evaluation import load
from .population import Population
from .rollout import simulator, Collector, tile, training, common


def rewards(measure, out, terminal, cfg):
    now = temporal_credit(
        measure, out["valid"], cfg["goal"], cfg["block"], discount=0.0
    )
    # Only the actual terminal action earns a completion bonus. The independent
    # full double-precision test also checks bilateral soft-tissue compression.
    return now + terminal * out["hit"].float()


def optim(actor, a):
    return ReadoutPPO(actor.net, sigma=a.sigma, seed=a.seed, lr=a.rate, epochs=a.epochs)


def configuration(p):
    common(p)
    p.add_argument(
        "--backend", choices=["standard", "fused", "overlap"], default="overlap"
    )
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--sigma", type=float, default=0.0001)
    p.add_argument("--rate", type=float, default=0.00025)
    p.add_argument("--epochs", type=int, default=2)


def explore(cfg, n, device, seed, channels):
    shape = ((cfg["period"] + cfg["block"] - 1) // cfg["block"], n, channels)
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, dtype=torch.float64, device=device, generator=generator)


def synchronize():
    torch.cuda.synchronize()
    return time.perf_counter()


def report(
    measures, out, stats, dt, final, cfg, learner, collector, noise, *, reference=False
):
    reward = rewards(measures, out, final, cfg)
    diag = learner.update(
        collector.series, noise, dt, final, reward, reference=reference
    )
    return dict(
        stats,
        **diag,
        raw_hits=int(out["hit"].sum()),
        returned=int(out["returned"].sum()),
        reached=int((out["depth"] >= cfg["goal"]).sum()),
        mean_depth=float(out["depth"].mean()),
        mean_duration=float(out["valid"].float().mean()),
        reward=float(reward.sum(0).mean()),
    )


def qualify(a, run):
    from motionlab.infra.warp import warp_scope

    torch.set_num_threads(1)
    start = time.perf_counter()
    pop = Population(a.archive, a.web, a.cache)
    actor, cfg, _ = load(a.weights, a.archive)
    m, x, tags, c = tile(training(pop, a, count=a.subjects), a.replicas)
    profile = dict(
        weight=sha(a.weights),
        cases=len(set(tags)),
        lanes=len(x),
        seed=a.seed,
        sigma=a.sigma,
        backend=a.backend,
    )
    print(profile, flush=True)
    with warp_scope(a.device):
        actor.to(a.device)
        initial = torch.as_tensor(x, device=a.device, dtype=torch.float32)
        env = simulator((m, x, tags, c), a.device, a.backend)
        try:
            from .technique import measurements

            collector = Collector(actor, measurements(actor, m, x, c))
            noise = explore(cfg, len(x), a.device, a.seed, m[0].nu)
            collector.episode(env, initial, cfg, noise=a.sigma * noise)
            t = synchronize()
            profile["setup_s"] = t - start
            sample = collector.episode(
                env, initial, cfg, noise=a.sigma * noise, record=True
            )
            profile["sample_s"] = synchronize() - t
            print("sample", profile, flush=True)
            rows = []
            base = None
            for entry in ("warm", "replay", "packed", "replay", "packed"):
                net = deepcopy(actor)
                learner = optim(net, a)
                t = synchronize()
                diag = report(
                    *sample, cfg, learner, collector, noise, reference=entry == "replay"
                )
                diag.update(seconds=synchronize() - t, mode=entry)
                if entry == "warm":
                    continue
                current = [learner.command.detach(), learner.response.detach()]
                if base is None:
                    base = [v.clone() for v in current]
                diag["max_weight_diff"] = max(
                    float((u - v).abs().max())
                    for u, v in zip(current, base, strict=True)
                )
                # Compare the actual score gradients once (last minibatch).
                grads = [learner.command.grad, learner.response.grad]
                if not rows:
                    raw = [v.clone() for v in grads]
                diag["relative_grad_diff"] = max(
                    float((u - v).norm() / v.norm().clamp_min(1.0e-12))
                    for u, v in zip(grads, raw, strict=True)
                )
                print(entry, diag, flush=True)
                rows.append(diag)
            profile["gpu_memory"] = torch.cuda.max_memory_allocated()
            profile["elapsed_s"] = synchronize() - start
            if not all(
                d["accepted"]
                and d["max_weight_diff"] < 1.0e-6
                and d["relative_grad_diff"] < 1.0e-3
                for d in rows
            ):
                raise ArithmeticError("Reject unqualified update or discrepancy")
            run.csv("update.csv", rows)
            run.json("timing.json", profile)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    configuration(p)
    a = p.parse_args()
    with workdir(a.out, peak=8 * MIB) as run:
        qualify(a, run)
