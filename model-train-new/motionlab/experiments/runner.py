"""Coordinate setup, training and publication. Evaluation receives immutable snapshots."""

import json
import time
from functools import partial
from pathlib import Path

import torch

from motionlab.body.anatomy import key
from motionlab.data.cohort import digest, labels, training
from motionlab.data.artifacts import sha, store
from motionlab.experiments.checkpoints import publish, restore
from motionlab.experiments.runtime import (
    backend_options,
    geometric_exclusions,
    normalize,
    worlds,
)
from motionlab.models import MusclePolicy
from motionlab.models.policies import load_policy
from motionlab.tasks import squat
from motionlab.training.loop import initialize, step
from motionlab.training.ppo import trainable


def report(row, out):
    print(json.dumps(row, allow_nan=False), file=out, flush=True)
    print(
        row["update"],
        row["hits"],
        row["valid_ticks"],
        row["epochs_accepted"],
        f"{row['kl']:.5g}",
        f"{row['command_rms']:.5g}",
        round(row["rollout_s"], 2),
        round(row["update_s"], 2),
        round(row["seconds"], 1),
        flush=True,
    )


def summarize(args, meta, rows, start, first):
    summary = {
        k: sum(r[k] for r in rows)
        for k in (
            "hits",
            "episodes",
            "useful_decisions",
            "valid_ticks",
            "strict_ticks",
            "restored_episodes",
            "physical_ticks",
            "terminal_inclusive_ticks",
            "rollout_s",
            "update_s",
            "epochs_accepted",
        )
    }
    summary.update(
        wall_s=time.perf_counter() - first,
        updates=len(rows),
        start=start,
        policy=sha(args.out / "policy.pt"),
        steps=summary["physical_ticks"],
        scheduled_ticks=meta["period"] * summary["episodes"],
    )
    store(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def run(
    args, *, setup=None, objective=None, on_checkpoint=None, movement=squat, subset=None
):
    """A custom shared setup must use the same termination semantics as movement."""
    backend = backend_options(args, task=movement)
    # Training statistics and resume metadata must see the resolved schedule.
    vars(args).update(backend)
    if min(args.updates, args.threads, args.pairs, args.epochs, args.save_every) < 1:
        raise ValueError("Expected positive counts")
    if args.seed < 0 or not 0 < args.sigma < 1 or not 0 <= args.error < 1:
        raise ValueError("Specify positive exploration and nonnegative execution error")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    net, meta = load_policy(args.student)
    if args.resume and args.warm:
        raise ValueError("Choose either a complete resume or a warm start")
    if any(i < 1 or i > args.updates for i in args.keep):
        raise ValueError("Invalid intermediate checkpoint")
    if args.geometry:
        args.excluded = geometric_exclusions(args.geometry, args.count)
        args.geometry_sha256 = sha(args.geometry)
    cases = training(meta["conditions"], args.count, excluded=args.excluded)
    if subset is not None:
        # Restriction only. A study cannot silently admit a development or blind case.
        wanted = set(subset)
        if not wanted or len(wanted) != len(subset) or not wanted <= set(labels(cases)):
            raise ValueError("Requested conditions must be a unique subset of training")
        narrowed = [(s, [w for w in ww if key(w, s) in wanted]) for s, ww in cases]
        cases = [(s, ww) for s, ww in narrowed if ww]
    ids = labels(cases)
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    config.update(
        student=sha(args.student),
        warm=sha(args.warm) if args.warm else None,
        cohort=digest(),
        cases=ids,
        period=meta["period"],
        block=meta["block"],
        goal=meta["goal"],
        mujoco=meta["mujoco"],
        torch=str(torch.__version__),
    )
    if objective is not None:
        config["objective"] = objective.spec
    movement.check_task(config)
    origin = normalize(net, cases, args.web, args.cache) if args.recenter else None
    if args.warm:
        old, prior = load_policy(args.warm)
        if (
            not isinstance(old, MusclePolicy)
            or old.relative != args.relative
            or (old.sensor_origin is not None) != args.recenter
            or prior.get("source") != config["student"]
            or prior.get("cohort") != config["cohort"]
            or not set(prior["rl_conditions"]).issubset(ids)
        ):
            raise ValueError("Warm start is incompatible with the student or cohort")
        net.load_state_dict(old.motor.state_dict())
        origin = old.sensor_origin
        config["prior_updates"] = prior.get("prior_updates", 0) + prior["update"]
    args.out.mkdir(exist_ok=False, parents=True)
    store(args.out / "config.json", config)
    first = time.perf_counter()
    create_worlds = setup or partial(worlds, task=movement)
    with create_worlds(
        cases,
        args.web,
        args.cache,
        args.device,
        args.threads,
        args.pairs,
        trace_limits=args.recover_limits,
        tile_pairs=args.tile_pairs,
        slots=args.slots,
        **backend,
    ) as (
        env,
        x,
        c,
        schedule,
    ):
        learner = initialize(net, origin, env.device, args)
        config["trainable"] = {
            k: v.numel() for k, v in trainable(learner.actor).items()
        }
        learner.training_state = getattr(objective, "training_state", None)
        start = restore(learner, args, config)
        if args.device != "native":
            config["fields"] = env.changed_fields
            if env.device.type == "cuda":
                config["gpu"] = torch.cuda.get_device_name(env.device)
        config["start_update"] = start
        config["setup_s"] = time.perf_counter() - first
        store(args.out / "config.json", config)
        print(
            "ready",
            len(cases),
            len(ids),
            env.lanes,
            env.device,
            round(config["setup_s"], 2),
            flush=True,
        )
        rows = []
        with (args.out / "curve.jsonl").open("w") as out:
            for i in range(start, args.updates):
                idx = schedule[i % len(schedule)]
                row = step(
                    learner, args, movement, objective, env, meta, x, c, idx, i, first
                )
                report(row, out)
                rows.append(row)
                publish(learner, args, meta, config, i + 1, on_checkpoint)
        summarize(args, meta, rows, start, first)
