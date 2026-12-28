"""Train an active or multiplicative muscle actor after the multi-stance Student.

One RL decision is a stochastic vector in a learned basis. At every lower-level
decision the network recomputes that basis, the original command and feedback.
The only signal delivered to physics is the resulting 354-channel excitation.
"""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.physics import mj
from motionlab.body.resets import load_starts, portable_model_digest, reset_digest
from motionlab.body.subjects import build
from motionlab.data.artifacts import store
from motionlab.experiments.studies._shared.family import (
    option_statistics,
    pack_pairs,
    paired_returns,
    pool_rollouts,
    projected_update,
    sample,
    subject_groups,
    training_batch,
)
from motionlab.experiments.studies._shared.trials import update
from motionlab.experiments.studies.body_transfer.historical import compare
from motionlab.infra.native import backend
from motionlab.models import FamilyMotor
from motionlab.models.latent import MODES, TRANSFER, FamilyActor

__all__ = [
    "MODES",
    "TRANSFER",
    "FamilyActor",
    "compare",
    "fit",
    "load_starts",
    "option_statistics",
    "pack_pairs",
    "paired_returns",
    "paired_summary",
    "pool_rollouts",
    "portable_model_digest",
    "projected_update",
    "reset_digest",
    "sample",
    "subject_groups",
    "train",
    "training_batch",
]


def train(
    weights,
    web,
    out,
    widths,
    mode,
    shape=(1.0, 1.0, 1.0),
    device="native",
    threads=4,
    pairs=8,
    updates=16,
    paired=False,
    seed=7,
    low=0.00125,
    high=0.00175,
    sigma=0.1,
    interval=4,
    scale=0.01,
    lr=0.0001,
    redraw=False,
    all_subjects=False,
    local=False,
    verify_seeds=None,
    pack=False,
    start_cache=None,
    dynamics_only=False,
):
    if dynamics_only and not pack:
        raise ValueError("Use --pack for the dynamics-only Warp schedule")
    if (
        min(threads, pairs, updates) < 1
        or not 0 <= low <= high <= 1
        or updates * pairs < len(widths or [])
    ):
        raise ValueError("Invalid sampling or insufficient budget for all conditions")
    if verify_seeds is not None and (
        len(set(verify_seeds)) != len(verify_seeds) or any(k <= 0 for k in verify_seeds)
    ):
        raise ValueError("Verification seeds must be unique positive integers")
    torch.manual_seed(seed)
    student, meta = FamilyMotor.load(weights)
    plan = subject_groups(meta["conditions"], widths, shape, pairs, all_subjects)
    patterns = None
    if mode in TRANSFER:
        if not all_subjects or not meta.get("probes") or redraw:
            raise ValueError(
                "Feedback transfer requires all subjects and their measured responses"
            )
        patterns = torch.zeros(
            (len(meta["probes"]) + 1, student.response_context.shape[1])
        )
    actor = FamilyActor(
        student, mode, sigma, interval, scale, local=local, patterns=patterns
    )
    if redraw and not actor.episodic:
        raise ValueError("Redraw ablation requires a contextual policy")
    if actor.episodic and not redraw:
        actor.interval = interval = (meta["period"] + meta["block"] - 1) // meta[
            "block"
        ]
    if device == "native":
        if pack:
            raise ValueError("Packed subject arrays require MuJoCo Warp")
        scope = nullcontext()
    else:
        from motionlab.infra.warp import warp_scope

        scope = warp_scope(device)
    setting = {
        "mode": mode,
        "pairs": pairs,
        "updates": updates,
        "seed": seed,
        "low": low,
        "high": high,
        "scale": scale,
        "paired": paired,
        "pack": pack,
        "dynamics_only": dynamics_only,
        "redraw": redraw,
        "local": local,
        "verify_seeds": verify_seeds,
        "device": device,
        "threads": threads,
        "sigma": sigma,
        "interval": interval,
        "lr": lr,
        "shape": None if all_subjects else list(shape),
        "widths": widths,
        "groups": [
            {"shape": list(s.values()), "widths": ww, "pairs": n} for s, ww, n in plan
        ],
        "student": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "period": meta["period"],
        "block": meta["block"],
        "goal": meta["goal"],
        "mujoco": mj.__version__,
    }
    with scope, ExitStack() as closing:
        groups = []
        response_vectors = {}
        models = [build(s) for s, _, _ in plan]
        if pack:
            from motionlab.infra.warp import WarpWorld

            half = [i for i, (_, _, n) in enumerate(plan) for _ in range(n)]
            world = WarpWorld(
                models[0],
                2 * pairs,
                device,
                subjects=(models, half * 2),
                dynamics_only=dynamics_only,
            )
            closing.callback(world.close)
            setting["packed_fields"] = world.changed_fields
        for m, (s, ww, n) in zip(models, plan, strict=True):
            if not pack:
                world = backend(m, 2 * n, threads, device)
                closing.callback(world.close)
            actor = actor.to(world.device)
            x, c = load_starts(m, web, ww, s, world.device, world.dtype, start_cache)
            with torch.no_grad():
                context = actor.context(c)
                if actor.count:
                    for i, w in enumerate(ww):
                        response_vectors[key(w, s)] = context[0][i, -actor.modes :]
                signal = actor.sense(x, context)
                first = actor.decode(signal, actor.policy(signal[0]))
                if not torch.equal(first, actor.student(x, context[0])[0]):
                    raise ValueError("Zero actor changes the original excitation")
            groups.append((world, x, c, n))
        if actor.count:
            keys = [meta["conditions"][i] for i in sorted(map(int, meta["probes"]))]
            actor.patterns[1:].copy_(torch.stack([response_vectors[k] for k in keys]))
            setting["patterns"] = keys
        out.mkdir(exist_ok=False, parents=True)
        store(out / "config.json", setting)
        print("started", setting, flush=True)
        actor.save(out / "zero.pt", meta)
        fit(actor, groups, meta, setting, out)
    if verify_seeds is not None:
        rows = compare(
            weights,
            web,
            out / "review.csv",
            [out / "policy.pt"],
            widths=widths,
            shape=shape,
            seeds=verify_seeds,
        )
        store(out / "review.json", paired_summary(rows))


def paired_summary(rows):
    """Count matched gains and losses separately from clean-trial retention."""
    result = {}
    for scope, noise in (("clean", False), ("perturbed", True)):
        subset = [
            r
            for r in rows
            if r["policy"] != "student" and bool(r["noise_seed"]) == noise
        ]
        if subset:
            result[scope] = {
                "trials": len(subset),
                "student": sum(r["success"] - r["delta"] for r in subset),
                "ppo": sum(r["success"] for r in subset),
                "gains": sum(r["delta"] > 0 for r in subset),
                "losses": sum(r["delta"] < 0 for r in subset),
            }
    return result


def fit(actor, groups, meta, settings, out):
    opt = torch.optim.Adam(
        [
            {"params": actor.policy.parameters(), "lr": settings["lr"]},
            {"params": actor.critic.parameters(), "lr": 0.0005},
        ],
        eps=1.0e-5,
    )
    device = groups[0][1].device
    generator = torch.Generator(device=device).manual_seed(settings["seed"] + 97)
    extra = (
        torch.Generator(device=device).manual_seed(settings["seed"] + 157)
        if settings["redraw"] or actor.count
        else None
    )
    start = time.monotonic()
    curve = []
    with (out / "learning.jsonl").open("w") as log:
        for i in range(settings["updates"]):
            t0 = time.monotonic()
            batches = []
            for world, x, c, n in groups:
                batch = training_batch(
                    x,
                    c,
                    n,
                    i,
                    meta,
                    actor,
                    generator,
                    settings["low"],
                    settings["high"],
                    extra,
                )
                batches.append(batch)
            if settings["pack"]:
                inputs = [(groups[0][0], pack_pairs(batches))]
            else:
                inputs = [(g[0], b) for g, b in zip(groups, batches, strict=True)]
            results = [
                sample(w, actor, meta, *b, paired=settings["paired"]) for w, b in inputs
            ]
            training, report, values = pool_rollouts(results)
            sampled = time.monotonic()
            stats = (
                projected_update(actor, *training)
                if actor.episodic
                else update(actor, opt, *training)
            )
            t1 = time.monotonic()
            row = dict(
                update=i + 1,
                steps=(i + 1) * report["episodes"] * meta["period"],
                seconds=t1 - start,
                rollout_s=sampled - t0,
                update_s=t1 - sampled,
                **report,
            )
            row.update(stats)
            if not all(np.isfinite(v) for v in row.values()):
                raise ValueError("Nonfinite training telemetry")
            row["valid_by_lane"] = values["valid"].tolist()
            row["pass_by_lane"] = values["hit"].int().tolist()
            row["depth_by_lane"] = values["depth"].tolist()
            row["score_by_lane"] = values["score"].tolist()
            if actor.count:
                row["option_by_lane"] = (
                    training[1][:, : actor.count].argmax(-1).tolist()
                )
            if actor.episodic:
                first = torch.cat([d[0][: r["episodes"]] for d, r, _ in results])
                row["conditional_mean"] = actor.policy(first).detach().tolist()
            curve.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                row["steps"],
                report["successes"],
                report["valid"],
                round(row["kl"], 6),
                round(report["motor_rms"], 7),
                round(report["mean_rms"], 7),
                round(t1 - start, 2),
                flush=True,
            )
            if i + 1 in {settings["updates"] // 2, settings["updates"]}:
                actor.save(
                    out / ("policy.pt" if i + 1 == settings["updates"] else "half.pt"),
                    meta,
                )
    store(
        out / "summary.json",
        {
            "steps": curve[-1]["steps"],
            "updates": len(curve),
            "valid": sum(v["valid"] for v in curve),
            "seconds": curve[-1]["seconds"],
            "decisions": sum(v["decisions"] for v in curve),
            "episodes": sum(v["episodes"] for v in curve),
            "successes": sum(v["successes"] for v in curve),
            "motor_rms": np.mean([v["motor_rms"] for v in curve]),
            "mean_rms": np.mean([v["mean_rms"] for v in curve]),
            "kl": np.mean([v["kl"] for v in curve]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "web", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--mode",
        choices=MODES,
        required=True,
    )
    p.add_argument("--paired", action="store_true")
    p.add_argument("--start-cache", type=Path)
    p.add_argument("--dynamics-only", action="store_true")
    p.add_argument(
        "--pack",
        action="store_true",
        help="Batch differing anatomies into one Warp launch",
    )
    p.add_argument(
        "--verify-seeds",
        nargs="*",
        type=int,
        help="After training, compare the final policy with its Student from standing",
    )
    p.add_argument(
        "--local", action="store_true", help="Include the frozen continuous body code"
    )
    p.add_argument(
        "--redraw",
        action="store_true",
        help="Refresh contextual exploration every interval",
    )
    p.add_argument("--widths", type=int, nargs="+")
    p.add_argument(
        "--all-subjects",
        action="store_true",
        help="Train one policy on every admitted Student condition",
    )
    p.add_argument("--shape", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    p.add_argument("--device", default="native", help="native, cpu (Warp) or cuda:N")
    for k, v in {
        "threads": 4,
        "pairs": 8,
        "updates": 16,
        "seed": 7,
        "low": 0.00125,
        "high": 0.00175,
        "sigma": 0.1,
        "interval": 4,
        "scale": 0.01,
        "lr": 0.0001,
    }.items():
        p.add_argument("--" + k, type=type(v), default=v)
    train(**vars(p.parse_args()))
