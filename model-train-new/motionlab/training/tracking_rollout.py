"""Synchronous next-frame control. Rollouts own records, not solver objects."""

from dataclasses import dataclass

import torch

from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking_rules import onset_severity, safe_substeps
from motionlab.tasks.tracking import Match, Targets, compare, observe, transition
from motionlab.training.actor_critic import Sequence


@dataclass
class Episode:
    batch: Sequence
    metrics: torch.Tensor
    matches: torch.Tensor
    expected: torch.Tensor
    failures: torch.Tensor | None = None
    distances: torch.Tensor | None = None

    def errors(self):
        """Late failures lose their suffix. Never count dead steps as data."""
        return (1.0 - self.matches.sum(0) / self.expected).clamp(0.0, 1.0)


@torch.no_grad()
def rollout(
    policy,
    reader,
    plan: Targets,
    weight,
    *,
    rng=None,
    show_goal=True,
    use_match=True,
    lattice=None,
    latent_rng=None,
    rules=None,
    execution=None,
    active_lanes=None,
):
    """Omitting rng runs the deterministic policy, never an exploration sample."""
    world = reader.world
    actor = policy.actor
    clock = plan.clock
    if actor.history_stride != clock.stride:
        raise ValueError("Policy history and control interval disagree")
    if rules is not None and (
        clock.early_feedback or clock.control_ms != 40 or not plan.dense
    ):
        raise ValueError("Per-decision tracking requires dense 40 ms targets")
    initial = (
        plan.initial if rules is None else rules.initial(plan.initial, actor.muscles)
    )
    x = reader.reset(initial, plan.origin, plan.feet)
    context = actor.context(plan.condition, actor.select(plan.standing))
    body = reader.observe(first=True)
    physical = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
    active = torch.ones(world.lanes, dtype=torch.bool, device=world.device)
    if active_lanes is not None:
        if world.engine != "native" or not 0 < active_lanes <= world.lanes:
            raise ValueError("A partial batch needs active native lanes")
        active[active_lanes:] = False
    failures, deviations = [], []
    memory = None
    steps = []
    scores = []
    matches = []
    goals = []
    features = []
    if rng is None:
        lattice = None
    if lattice is not None and (latent_rng is None or latent_rng is rng):
        raise ValueError("Lattice requires a separate, reproducible latent stream")

    def goal(t):
        return plan.tokens(physical, body, t, weight, show_goal).to(actor.center)

    for t in range(plan.horizon):
        target = goal(t)
        goals.append(target)
        ctx = actor.tracking(context, target, peak=plan.peak)
        state = actor.select(x)
        noise = (
            None
            if rng is None
            else torch.randn(
                (world.lanes, actor.muscles),
                generator=rng,
                device=state.device,
                dtype=state.dtype,
            )
        )
        if lattice is None:
            policy_out, raw, memory = policy.advance(state, ctx, memory, white=noise)
        else:
            # Pair the common draws on the 40 ms grid for the clock comparison.
            if t % clock.stride == 0 or t % lattice.period == 0:
                fresh = torch.randn(
                    (world.lanes, actor.memory_size),
                    device=state.device,
                    dtype=actor.center.dtype,
                    generator=latent_rng,
                )
            if t % lattice.period == 0:
                latent = fresh
            policy_out, raw, memory, rows = lattice.step(
                policy,
                state,
                ctx,
                memory,
                noise.to(actor.center),
                latent,
                heads=execution.active(active) if execution is not None else None,
            )
            features.append(rows)
        u = memory.issued.to(world.dtype)
        readings = []
        substeps = []
        severity = []
        valid = active
        partial = []
        scores_valid = []
        prior_body = physical
        for j in range(clock.ticks):
            if world.engine == "native":
                x, metrics = world.step(u, active=active.numpy())
                if active_lanes is not None and active_lanes < world.lanes:
                    # Unsampled lanes may have no first margin reading (+inf).
                    # They contribute neither a transition nor a terminal.
                    metrics[active_lanes:] = 0
            else:
                x, metrics = world.step(u)
            readings.append(metrics)
            if rules is not None and rules.progress:
                substeps.append(safe_substeps(world, metrics))
                if rules.onset:
                    severity.append(onset_severity(world, metrics, substeps[-1]))
            violation = (
                strict_terminal(metrics)
                if rules is None
                else rules.tick_failure(metrics)
            )
            active = active & ~violation
            if clock.early_feedback:
                body = reader.observe()
                after = observe(body, plan.origin, plan.neutral, prior_body.peak)
                interval = compare(prior_body, after, plan.at(t, j), plan.at(t, j + 1))
                partial.append(interval)
                scores_valid.append(active)
                prior_body = after
        readings = torch.stack(readings)
        if not torch.isfinite(readings).all() or not torch.isfinite(x).all():
            raise FloatingPointError("Invalid physics or Warp capacity exceeded")
        scores.append(readings)
        if clock.early_feedback:
            fit = Match(*(torch.stack(v) for v in zip(*partial, strict=True)))
            quality = fit.quality * fit.motion.clamp_min(0)
            matches.append(torch.where(torch.stack(scores_valid), quality, 0.0).mean(0))
        else:
            body = reader.observe()
            after = observe(body, plan.origin, plan.neutral, physical.peak)
            next_goal = (
                plan.at(t + 1)
                if rules is None
                else plan.at_stop(t, rules.tick_failure(readings))
            )
            fit = compare(physical, after, plan.at(t), next_goal)
            matches.append(
                torch.where(active, fit.quality * fit.motion.clamp_min(0), 0.0)
            )
        at_end = plan.remaining == t + 1
        if not use_match:
            fit = fit._replace(reward=torch.zeros_like(fit.reward))
        if rules is None:
            reward, duration, terminal = transition(
                valid, strict_terminal(readings), at_end, fit, clock=clock
            )
        else:
            reward, duration, terminal, failure, deviation = rules.outcome(
                valid,
                readings,
                at_end,
                after,
                next_goal,
                x,
                u,
                fit,
                substeps=torch.stack(substeps) if substeps else None,
                severity=torch.stack(severity) if severity else None,
                weight=weight,
            )
            active = active & ~failure
            matches[-1] = torch.where(active, matches[-1], 0.0)
            failures.append(failure)
            deviations.append(deviation)
        steps.append(
            (
                state,
                memory.issued,
                raw,
                policy_out.mean,
                policy_out.std,
                policy_out.value,
                reward.to(state),
                duration.to(state),
                terminal,
            )
        )
        physical = after
        active = active & ~at_end
        if not active.any():
            break
    bootstrap = torch.zeros_like(policy_out.value)
    if active.any():
        ctx = actor.tracking(context, goal(len(steps)), peak=plan.peak)
        if execution is None:
            estimate = policy.advance(actor.select(x), ctx, memory)[0].value
        else:
            estimate = actor._online(
                actor.select(x), ctx, memory, execution.active(active)
            )[0][2]
        bootstrap = torch.where(active, estimate, bootstrap)
    attrs = actor.tracking(context, torch.stack(goals), peak=plan.peak)
    states, *other = [torch.stack(parts) for parts in zip(*steps, strict=True)]
    data = Sequence(
        states,
        attrs,
        *other,
        bootstrap,
        lattice,
        torch.stack(features) if features else None,
        lattice.snapshot(policy) if lattice is not None else None,
    )
    return Episode(
        data,
        torch.cat(scores),
        torch.stack(matches),
        plan.remaining.clamp_max(plan.horizon),
        torch.stack(failures) if failures else None,
        torch.stack(deviations) if deviations else None,
    )
