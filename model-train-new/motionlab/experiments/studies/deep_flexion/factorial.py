"""Paired PPO with frozen F6 as the common starting point, no controller at test time."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.warp import warp_scope
from motionlab.training.motor_ppo import MotorPPO
from motionlab.training.ppo import trainable
from .evaluation import load
from .fresh import policy_record, save
from .policy_step import explore, rewards, synchronize
from .population import Population
from .rollout import Collector, simulator, tile
from .technique import measurements
from .transfer_batch import balanced, basis, law

ARMS = {
    "A": ("head", "iid"),
    "B": ("full", "iid"),
    "C": ("head", "both"),
    "D": ("full", "both"),
    "T": ("full", "smooth"),
    "S": ("full", "spatial"),
}


class Observed(Collector):
    def __init__(self, actor, cond):
        self.observations = []
        super().__init__(actor, cond)

    def decide(self, state, i):
        if self.record:
            self.observations.append(state.detach().clone())
        return super().decide(state, i)


def checked(rec):
    if rec["schema"] != 1 or len(rec["curve"]) != rec["round"]:
        raise ValueError("Corrupt trial")
    if not all(torch.isfinite(v).all() for v in rec["optimizer"]["actor"].values()):
        raise ValueError("Non-finite checkpoint")


def fit(a, sim, data, q, digests, folder, arm, seed):
    begin = synchronize()
    scope, mode = ARMS[arm]
    net, cfg, _ = load(a.weights, a.archive)
    net = net.to(a.device)
    models, x, tags, c = data
    c = measurements(net, models, x, c)
    cond = torch.as_tensor(c, device=a.device)
    init = torch.as_tensor(x, device=a.device, dtype=torch.float32)
    noise = law(q, mode)
    learner = MotorPPO(
        net,
        scope=scope,
        replicas=a.replicas,
        seed=seed,
        rate=a.rate,
        epochs=a.epochs,
        kl=a.kl,
        horizon=a.horizon,
    )
    n = len(x)
    spec = dict(
        schema=1,
        arm=arm,
        scope=scope,
        base=sha(a.weights),
        sources=digests,
        policy="pre-clamp",
        mode=mode,
        share=noise.share,
        rho=noise.rho,
        rank=noise.basis.shape[1],
        sigma=a.sigma,
        rate=a.rate,
        kl=a.kl,
        epochs=a.epochs,
        seed=seed,
        lanes=n,
        replicas=a.replicas,
        horizon=a.horizon,
        initial=hashlib.sha256(x).hexdigest(),
        condition=hashlib.sha256(c).hexdigest(),
        names=tags[: n // a.replicas],
        pitch=25.0,
        goal=cfg["goal"],
        block=cfg["block"],
        period=cfg["period"],
        dt=models[0].opt.timestep,
        backend="overlap",
        trainable={k: v.numel() for k, v in trainable(learner.replay).items()},
    )
    with workdir(folder, peak=1280 * MIB, resume=a.resume) as run:
        curve = []
        if a.resume:
            record = torch.load(run.latest(), map_location="cpu", weights_only=True)
            checked(record)
            if record["config"] != spec:
                raise ValueError("Mismatched continuation")
            learner.restore(record["optimizer"])
            curve = record["curve"]
            del record
        else:
            run.json("config.json", spec)
        if len(curve) >= a.steps:
            raise ValueError("Already done")
        print(
            folder.name,
            "ready",
            scope,
            mode,
            sum(spec["trainable"].values()),
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats()
        for k in range(len(curve) + 1, a.steps + 1):
            run.disk.check(640 * MIB)
            t0 = synchronize()
            # Rebuild the condition cache on EVERY update, including after resume.
            agent = Observed(net, c)
            white = explore(cfg, n, a.device, seed + 1009 * k, models[0].nu)
            actual = noise.draw(white) * a.sigma
            measures, out, stats, dt, term = agent.episode(
                sim, init, cfg, noise=actual, record=True
            )
            reward = rewards(measures, out, term, cfg)
            t1 = synchronize()
            result = learner.update(
                agent.observations,
                cond,
                agent.series,
                white,
                noise,
                a.sigma,
                dt,
                term,
                reward,
            )
            t2 = synchronize()
            raw = torch.stack([row[2] for row in agent.series])
            change = ((raw + actual[: len(raw)]).clamp(0, 1) - raw.clamp(0, 1))[
                dt[: len(raw)] > 0
            ]
            hits = out["hit"].view(a.replicas, -1)
            result.update(
                round=k,
                attempts=n,
                hits=int(hits.sum()),
                varied=int((hits.any(0) & ~hits.all(0)).sum()),
                condition_hits=hits.sum(0).tolist(),
                depth=int((out["depth"] >= cfg["goal"]).sum()),
                returned=int(out["returned"].sum()),
                reward=float(reward.sum(0).mean()),
                live_steps=5 * stats["active_ticks"],
                computed_steps=5 * stats["computed_ticks"],
                rms=float(change.square().mean().sqrt()),
                sample_s=t1 - t0,
                update_s=t2 - t1,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            curve.append(result)
            run.json("curve.json", curve, replace=True)
            run.disk.publish(
                "curve.jsonl",
                MIB,
                lambda f: f.write(
                    "".join(
                        json.dumps(t, allow_nan=False) + "\n" for t in curve
                    ).encode()
                ),
                replace=True,
            )
            print(
                folder.name,
                k,
                "hits",
                result["hits"],
                "deep",
                result["depth"],
                "updates",
                result["epochs_accepted"],
                "kl",
                round(result["kl"], 6),
                "rms",
                format(result["command_rms"], ".2g"),
                "sec",
                round(t1 - t0, 2),
                round(t2 - t1, 2),
                "GB",
                round(result["peak_bytes"] / 1.0e9, 2),
                flush=True,
            )
            del agent, measures, raw, white, actual, change
            if k % a.snapshot == 0 or k == a.steps:
                run.snapshot(
                    k,
                    dict(
                        schema=1,
                        config=spec,
                        round=k,
                        curve=curve,
                        optimizer=learner.state(),
                    ),
                    bound=600 * MIB,
                    validate=checked,
                )
        name = "policy.pt" if a.steps == 16 else f"step{a.steps}.pt"
        key = save(
            run, name, policy_record(net, dict(cfg, online=dict(spec, updates=a.steps)))
        )
        info = dict(
            policy=key,
            total_s=synchronize() - begin,
            steps=a.steps,
            retired=run.index["removed"],
            **{
                k: sum(r[k] for r in curve)
                for k in (
                    "attempts",
                    "hits",
                    "depth",
                    "returned",
                    "epochs_accepted",
                    "sample_s",
                    "update_s",
                    "live_steps",
                    "computed_steps",
                    "decisions",
                )
            },
        )
        run.json("summary.json" if a.steps == 16 else f"summary-{a.steps}.json", info)
        print(folder.name, "DONE", info, flush=True)


def main(a):
    torch.set_num_threads(1)
    started = time.perf_counter()
    pop = Population(a.archive, a.web, a.cache, workers=10)
    data = tile(pop.setup(balanced()), a.replicas)
    with warp_scope(a.device):
        q, digests = basis(a.inputs, a.device)
        sim = simulator(data, a.device, "overlap")
        try:
            print(
                "prepared", len(data[0]), round(synchronize() - started, 2), flush=True
            )
            for seed in a.seeds:
                for arm in a.arms:
                    folder = a.root / f"{a.prefix}-{arm}{seed}"
                    fit(a, sim, data, q, digests, folder, arm, seed)
                    gc.collect()
        finally:
            sim.close()
    print("series seconds", time.perf_counter() - started, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "archive", "weights", "cache", "inputs", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--prefix", default="76")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list("ABCD"))
    p.add_argument("--seeds", nargs="+", type=int, default=[7101])
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--snapshot", type=int, default=8)
    p.add_argument("--rate", type=float, default=2.0e-7)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--kl", type=float, default=0.025)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.0005)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if (
        not args.prefix.replace("-", "").isalnum()
        or min(
            args.replicas,
            args.horizon,
            args.steps,
            args.snapshot,
            args.sigma,
            args.rate,
        )
        <= 0
    ):
        p.error("Invalid run configuration")
    main(args)
