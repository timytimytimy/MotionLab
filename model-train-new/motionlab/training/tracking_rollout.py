"""Synchronous next-frame control. Rollouts own records, not solver objects."""

from dataclasses import dataclass
import torch
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import Match, Targets, observe, compare, transition
from motionlab.training.actor_critic import Sequence


@dataclass
class Episode:
    batch: Sequence
    metrics: torch.Tensor
    matches: torch.Tensor
    expected: torch.Tensor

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
):
    """Omitting rng runs the deterministic policy, never an exploration sample."""
    world = reader.world
    actor = policy.actor
    clock = plan.clock
    if actor.history_stride != clock.stride:
        raise ValueError("Policy history and control interval disagree")
    x = reader.reset(plan.initial, plan.origin, plan.feet)
    context = actor.context(plan.condition, actor.select(plan.standing))
    body = reader.observe(first=True)
    physical = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
    active = torch.ones(world.lanes, dtype=torch.bool, device=world.device)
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
                policy, state, ctx, memory, noise.to(actor.center), latent
            )
            features.append(rows)
        u = memory.issued.to(world.dtype)
        readings = []
        valid = active
        partial = []
        scores_valid = []
        prior_body = physical
        for j in range(clock.ticks):
            if world.engine == "native":
                x, metrics = world.step(u, active=active.numpy())
            else:
                x, metrics = world.step(u)
            readings.append(metrics)
            active = active & ~strict_terminal(metrics)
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
            fit = compare(physical, after, plan.at(t), plan.at(t + 1))
            matches.append(
                torch.where(active, fit.quality * fit.motion.clamp_min(0), 0.0)
            )
        at_end = plan.remaining == t + 1
        if not use_match:
            fit = fit._replace(reward=torch.zeros_like(fit.reward))
        reward, duration, terminal = transition(
            valid, strict_terminal(readings), at_end, fit, clock=clock
        )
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
        estimate = policy.advance(actor.select(x), ctx, memory)[0].value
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
    )
