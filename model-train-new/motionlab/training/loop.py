"""One physical rollout and PPO update. All file access belongs to the experiment."""

import time
from dataclasses import dataclass

import torch

from motionlab.models import MusclePolicy
from motionlab.training.ppo import LayerwiseAdam, optimize, trainable
from motionlab.training.sampling import collect


@dataclass
class Learner:
    actor: MusclePolicy
    optimizer: torch.optim.Optimizer
    rng: torch.Generator
    error_rng: torch.Generator
    training_state: object | None = None


def initialize(net, origin, device, args):
    actor = MusclePolicy(net, args.relative, sensor_origin=origin).to(device).train()
    if args.context_only:
        for name, param in trainable(actor).items():
            if name not in ("motor.encoder", "motor.response_context"):
                param.requires_grad_(False)
    optimizer_type = LayerwiseAdam if args.layerwise else torch.optim.Adam
    opt = optimizer_type(trainable(actor).values(), lr=args.lr)
    rng = torch.Generator(device=device).manual_seed(97 + args.seed)
    error_rng = torch.Generator(device=device).manual_seed(157 + args.seed)

    return Learner(actor, opt, rng, error_rng)


def step(learner, args, task, objective, env, meta, x, c, idx, i, first):
    actor, opt = learner.actor, learner.optimizer
    rng, error_rng = learner.rng, learner.error_rng
    t0 = time.perf_counter()
    batch = collect(
        env,
        actor,
        meta,
        x[idx],
        c[idx],
        args.sigma,
        rng,
        task=task,
        execution_error=args.error,
        error_rng=error_rng,
        keep_metrics=objective is not None,
        recover_limits=args.recover_limits,
        noise_process=getattr(objective, "noise_process", None),
    )
    if hasattr(objective, "before_update"):
        extra = objective.before_update(learner, batch, idx, i)
    else:
        extra = objective(batch, idx) if objective is not None else {}
    stats = task.describe(batch, idx)
    stats.update(extra)
    stats["physical_ticks"] = (
        env.physical_ticks if args.compact or args.slots else len(idx) * meta["period"]
    )
    stats["terminal_inclusive_ticks"] = stats["valid_ticks"] + int(
        (batch.outcome["valid"] < meta["period"]).sum()
    )
    if (args.compact or args.slots) and env.terminal_inclusive_ticks != stats[
        "terminal_inclusive_ticks"
    ]:
        raise RuntimeError("Compaction changed the terminal boundaries")
    if args.slots:
        stats["refills"] = env.refills
    t1 = time.perf_counter()
    result = optimize(actor, opt, batch, epochs=args.epochs, max_kl=args.max_kl)
    if hasattr(objective, "after_update"):
        result.update(objective.after_update(learner, batch, idx, i))
    t2 = time.perf_counter()
    row = dict(
        update=i + 1,
        rollout_s=t1 - t0,
        update_s=t2 - t1,
        seconds=t2 - first,
        **stats,
        **result,
    )
    if env.device.type == "cuda":
        row["memory_gb"] = (
            torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        ) / 1e9

    return row
