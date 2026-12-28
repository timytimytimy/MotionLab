"""Physical rollout collection. The supplied movement owns credit and termination."""

from dataclasses import dataclass

import torch

from motionlab.training.exploration import execution, exploration, fill_queue


@dataclass
class Rollout:
    state: torch.Tensor
    condition: torch.Tensor
    mean: torch.Tensor
    noise: torch.Tensor
    active: torch.Tensor
    outcome: dict
    sigma: float
    replay_terms: object | None = None


@torch.no_grad()
def collect(
    world,
    actor,
    meta,
    start,
    condition,
    sigma,
    rng,
    *,
    task,
    paired=True,
    execution_error=0.0,
    error_rng=None,
    keep_metrics=False,
    recover_limits=False,
    profile=None,
    noise_tile=None,
    noise_process=None,
):
    if noise_process is not None and (
        not paired
        or not sigma
        or execution_error
        or noise_tile
        or hasattr(world, "start_jobs")
    ):
        raise ValueError(
            "Structured exploration needs paired rollouts without extra noise or slot reuse"
        )
    period, block = meta["period"], meta["block"]
    if hasattr(world, "start_jobs"):
        if not paired or recover_limits or execution_error:
            raise ValueError(
                "Queued collection requires strict paired episodes with no extra disturbance"
            )
        return collect_pool(
            world,
            actor,
            meta,
            start,
            condition,
            sigma,
            rng,
            terminal=task.strict_terminal,
            score=task.credit,
            measurement_width=task.MEASUREMENT_WIDTH,
            keep_metrics=keep_metrics,
            noise_tile=noise_tile,
            profile=profile,
        )
    lanes = len(start)
    if paired and (
        lanes % 2
        or not torch.equal(start[: lanes // 2], start[lanes // 2 :])
        or not torch.equal(condition[: lanes // 2], condition[lanes // 2 :])
    ):
        raise ValueError("Paired rollouts must share their actual initial state")
    if not 0 <= sigma < 1 or not 0 <= execution_error < 1:
        raise ValueError("Invalid exploration or execution scale")
    if execution_error and error_rng is None:
        raise ValueError("Execution errors require an independent generator")
    if profile is not None:
        profile.mark("reset")
    x = world.start(start)
    if profile is not None:
        profile.mark("actor")
    context = actor.context(condition, x)
    memory = None
    states, means, draws, measures, clearances = [], [], [], [], []
    size = lanes // 2 if paired else lanes
    if noise_tile is not None and (
        not paired or not sigma or execution_error or not noise_tile
    ):
        raise ValueError("Matched benchmark streams require paired exploration only")
    for t in range(period):
        if t % block == 0:
            if profile is not None:
                profile.mark("actor")
            # Native and graph-captured backends both reuse the state buffer.
            states.append(x.clone())
            mean, memory = actor(x, context, memory)
            if profile is not None:
                profile.mark("explore")
            eps = exploration(mean, size, sigma, rng, paired, noise_tile)
            if noise_process is not None:
                eps = noise_process.draw(t // block, eps)
            command = (mean + sigma * eps).clamp(0.0, 1.0).to(world.dtype)
            means.append(mean)
            draws.append(eps)
        u = execution(command, size, execution_error, error_rng, paired)
        if profile is not None:
            profile.mark("physics")
        x, metrics = world.step(u)
        measures.append(metrics)
        if recover_limits:
            clearances.append(task.substep_clearance(world))
    if profile is not None:
        profile.mark("credit")
    values = torch.stack(measures)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite physics or world capacity overflow")
    outcome = task.score_rollout(
        world, values, meta["goal"], clearances if recover_limits else None
    )
    if keep_metrics:
        if recover_limits:
            raise ValueError("Decision-level credit needs strict physical prefixes")
        outcome["measures"] = values
    # Include the decision that caused failure. No decisions from the invalid
    # suffix are allowed to influence the objective.
    active = (
        torch.arange(0, period, block, device=x.device)[:, None] <= outcome["valid"]
    )
    return Rollout(
        torch.stack(states),
        condition,
        torch.stack(means),
        torch.stack(draws),
        active,
        outcome,
        float(sigma),
    )


@torch.no_grad()
def collect_pool(
    pool,
    actor,
    meta,
    start,
    condition,
    sigma,
    rng,
    *,
    terminal,
    score,
    measurement_width,
    keep_metrics=False,
    noise_tile=None,
    profile=None,
):
    """Same paired 354-channel actor, credit, and PPO replay as motor_ppo.collect."""

    period, block = meta["period"], meta["block"]
    nj = len(start)
    pairs = nj // 2
    if not (
        0 < sigma < 1
        and nj % 2 == 0
        and torch.equal(start[:pairs], start[pairs:])
        and torch.equal(condition[:pairs], condition[pairs:])
    ):
        raise ValueError("Expected matched starts and opposite paired exploration")
    if profile:
        profile.mark("reset")
    pool.start_jobs(start)
    # PPO replays nj rows at a time. The physical queue must not change the
    # computation shape of the policy (which can select a different GEMM).
    n = nj
    if profile:
        profile.mark("actor")
    # Memory=None is not equivalent to a zero vector here. Run the first
    # decision once per job on the actual reset state with the true initial prior.
    ctx = actor.context(condition, start)
    first = []
    hidden = []
    for a in range(0, nj, n):
        sl = slice(a, a + n)
        mean, h = actor(start[sl], tuple(v[sl] if v is not None else None for v in ctx))
        first.append(mean)
        hidden.append(h)
    memory = torch.cat(hidden)
    decisions = (period + block - 1) // block
    states = start.new_zeros((decisions, *start.shape))
    states[0].copy_(start)
    means = mean.new_zeros((decisions, nj, mean.shape[-1]))
    means[0].copy_(torch.cat(first))
    if profile:
        profile.mark("explore")
    noise = torch.empty_like(means)
    fill_queue(noise, pairs, noise_tile or [rng])
    commands = (means[0] + sigma * noise[0]).clamp(0, 1).to(start.dtype)
    values = start.new_zeros((period, nj, measurement_width))

    def finished(length, metrics):
        return (length >= period) | terminal(metrics)

    t = 0
    while pool.count:
        if t and (pool.refills or t % block == 0):
            if profile:
                profile.mark("actor")
            ids = pool.active_jobs
            age = pool.ticks[ids]
            due = ids[(age > 0) & (age % block == 0)]
            if len(due):
                # Pad to a common inference batch to avoid changes in GEMM
                # algorithms when a single trajectory needs an action.
                # Preserve logical row order as well as the inference width.
                mu, h = actor(pool.state, ctx, memory)
                at = pool.ticks[due] // block
                states[at, due] = pool.state[due]
                means[at, due] = mu[due]
                memory[due] = h[due]
                commands[due] = (
                    (mu[due] + sigma * noise[at, due]).clamp(0, 1).to(start.dtype)
                )
        if profile:
            profile.mark("physics")
        ids, age, metrics = pool.advance(commands, finished)
        values[age, ids] = metrics
        t += 1
    if profile:
        profile.mark("credit")
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite or overflow in queued physics")
    outcome = score(values, meta["goal"])
    if keep_metrics:
        outcome["measures"] = values
    if not torch.equal(pool.ticks, (outcome["valid"] + 1).clamp_max(period)):
        raise RuntimeError("Queue lost or repeated a transition")
    active = (
        torch.arange(0, period, block, device=start.device)[:, None] <= outcome["valid"]
    )
    return Rollout(states, condition, means, noise, active, outcome, float(sigma))
