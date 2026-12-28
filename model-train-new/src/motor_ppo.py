"""Direct PPO on the 354-muscle recurrent network.

Every 40 ms a *new* joint Gaussian action is drawn. The bounded excitation
is a deterministic function of the raw action, which is the variable scored
by PPO. No random forces or actuator disturbances are needed for exploration.
"""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from conditioned_motor import FamilyMotor
from muscle_batch import (
    control_intact,
    credit,
    limit_scales,
    recovered_ticks,
    strict_terminal,
    substep_clearance,
)
from physics import mj


def initial_shift(motor, code):
    """The trained sensory offset when recurrent memory is zero.

    readout operates on the tensor product of subject code and (1, memory).
    Only the leading coefficient of each block contributes at reset.
    """
    h, n = motor.expected.shape
    return code[..., : motor.encoder.shape[1]] @ motor.readout[:: h + 1, :n]


@torch.no_grad()
def fit_origin(motor, initial, condition):
    """Single observation mean fitted on the original training starts only."""
    if (
        initial.ndim != 2
        or condition.ndim != 2
        or not len(initial)
        or len(initial) != len(condition)
    ):
        raise ValueError("Expected matching training states and measurements")
    b = motor.body
    observed = initial[:, b.indices].to(b.center)
    offset = initial_shift(motor, motor.encode(condition))
    return (observed - offset * b.scale).mean(0)


class MusclePolicy(nn.Module):
    """Use the student's actual nominal and feedback matrices in the PPO graph."""

    def __init__(self, motor, relative=False, *, sensor_origin=None):
        super().__init__()
        if motor.response_map is None or motor.body.forecast is None:
            raise ValueError("Expected a fitted recurrent muscle policy")
        self.motor = motor.float()
        self.relative = relative
        if sensor_origin is not None:
            if (
                relative
                or sensor_origin.shape != motor.body.center.shape
                or not torch.isfinite(sensor_origin).all()
            ):
                raise ValueError("Invalid or ambiguous reset normalization")
            sensor_origin = sensor_origin.detach().clone().to(motor.body.center)
        self.register_buffer("sensor_origin", sensor_origin)
        indices = motor.body.indices
        if relative and (len(indices) < 3 or int(indices[2]) != 2):
            raise ValueError("Missing vertical root coordinate")
        # Unused in the conditional branch. The active base is motor.nominal.
        self.motor.body.base.requires_grad_(False)
        for p in self.parameters():
            if not p.numel():
                p.requires_grad_(False)

    def context(self, condition, initial):
        code = self.motor.encode(condition)
        if self.sensor_origin is not None:
            # Estimate the subject offset before applying the nonlinear
            # sensory encoder. A corrupted first hidden state cannot bias
            # the normalization. No excitation or target posture is stored.
            b = self.motor.body
            origin = self.sensor_origin + initial_shift(self.motor, code) * b.scale
            return code, initial[..., b.indices] - origin
        if not self.relative:
            return code, None
        # Express vertical motion relative to the observed starting height.
        # A fixed offset to the observation never enters the simulator state.
        _, _, error, _ = self.motor(initial, code, details="response")
        offset = error[..., 2] * self.motor.body.scale[2]
        return code, offset

    def forward(self, state, context, memory=None):
        code, offset = context
        if offset is not None:
            state = state.clone()
            if self.sensor_origin is not None:
                ix = self.motor.body.indices
                state[..., ix] = state[..., ix] - offset
            else:
                state[..., 2] = state[..., 2] - offset
        return self.motor(state, code, memory)

    def controller(self, condition, *, feedback=True):
        if not feedback:
            raise ValueError("Only the complete feedback policy is supported")
        context = memory = None

        @torch.no_grad()
        def advance(state):
            nonlocal context, memory
            if context is None:
                context = self.context(torch.as_tensor(condition), state)
            action, memory = self(state, context, memory)
            return action

        return advance

    def record(self, meta):
        return {
            "architecture": "muscle-ppo-v1",
            "state": self.motor.state_dict(),
            "relative": self.relative,
            "sensor_origin": self.sensor_origin,
            "meta": meta,
        }

    @classmethod
    def from_record(cls, record):
        if (
            record["architecture"] != "muscle-ppo-v1"
            or record["meta"]["mujoco"] != mj.__version__
        ):
            raise ValueError("Incompatible policy or physics version")
        return cls(
            FamilyMotor.from_state(record["state"]),
            record["relative"],
            sensor_origin=record.get("sensor_origin"),
        ), record["meta"]


@dataclass
class Rollout:
    state: torch.Tensor
    condition: torch.Tensor
    mean: torch.Tensor
    noise: torch.Tensor
    active: torch.Tensor
    outcome: dict
    sigma: float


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
    paired=True,
    execution_error=0.0,
    error_rng=None,
    keep_metrics=False,
    recover_limits=False,
    profile=None,
    noise_tile=None,
):
    period, block = meta["period"], meta["block"]
    if hasattr(world, "start_jobs"):
        from rollout_pool import collect_pool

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
            terminal=strict_terminal,
            score=credit,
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
            if noise_tile is not None:
                if size % len(noise_tile):
                    raise ValueError(
                        "Each benchmark stream must cover the same number of pairs"
                    )
                eps = torch.cat(
                    [
                        torch.randn(
                            (size // len(noise_tile), mean.shape[-1]),
                            device=mean.device,
                            dtype=mean.dtype,
                            generator=g,
                        )
                        for g in noise_tile
                    ]
                )
            else:
                eps = (
                    torch.randn(
                        (size, mean.shape[-1]),
                        device=mean.device,
                        dtype=mean.dtype,
                        generator=rng,
                    )
                    if sigma
                    else torch.zeros_like(mean[:size])
                )
            if paired:
                eps = torch.cat((eps, -eps))
            command = (mean + sigma * eps).clamp(0.0, 1.0).to(world.dtype)
            means.append(mean)
            draws.append(eps)
        u = command
        if execution_error:
            error = torch.randn(
                (size, u.shape[-1]), device=u.device, dtype=u.dtype, generator=error_rng
            )
            if paired:
                error = error.repeat(2, 1)
            u = (u + execution_error * error).clamp(0.0, 1.0)
        if profile is not None:
            profile.mark("physics")
        x, metrics = world.step(u)
        measures.append(metrics)
        if recover_limits:
            clearances.append(substep_clearance(world))
    if profile is not None:
        profile.mark("credit")
    values = torch.stack(measures)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite physics or world capacity overflow")
    outcome = credit(values, meta["goal"])
    if keep_metrics:
        if recover_limits:
            raise ValueError("Decision-level credit needs strict physical prefixes")
        outcome["measures"] = values
    if recover_limits:
        residual = torch.stack(clearances)
        if not torch.allclose(values[:, :, 8], residual.amin(2), atol=1e-5, rtol=1e-5):
            raise ValueError("Substep and ordinary joint clearance disagree")
        recover = recovered_ticks(
            residual, control_intact(values), *limit_scales(world.m)
        )
        strict = outcome
        outcome = credit(values, meta["goal"], recovered=recover)
        if not torch.equal(outcome["hit"], strict["hit"]):
            raise AssertionError("Learning masks cannot change official success")
        outcome["strict_valid"] = strict["valid"]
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


def advantages(score):
    """Paired control variate using the same start and opposite exploration."""
    if score.ndim != 1 or not len(score) or len(score) % 2:
        raise ValueError("Need two paired halves")
    a, b = score.float().chunk(2)
    half = (a - b) * 0.5
    both = torch.cat((half, -half))
    return both / both.square().mean().sqrt().clamp_min(1e-6)


def surrogate(current, old, epsilon, sigma, advantage):
    if not sigma > 0:
        raise ValueError("Deterministic assessment cannot train PPO")
    drift = (current - old) / sigma
    kl = 0.5 * drift.square().sum(-1)
    log_ratio = (drift * epsilon).sum(-1) - kl
    ratio = log_ratio.clamp(-20, 20).exp()
    obj = torch.minimum(advantage * ratio, advantage * ratio.clamp(0.8, 1.2))
    return -obj, kl, ((ratio - 1).abs() > 0.2).float()


def replay(actor, batch, *, grad, horizon=8):
    """Unroll current memory from reset; truncate only the gradient history.

    Recomputing the hidden state matters even at fixed observations because
    the recurrent weights now change. The current policy never consumes a
    hidden state taken from an older network.
    """
    adv = batch.outcome.get("decision_advantage")
    if adv is None:
        adv = advantages(batch.outcome["score"])
    elif adv.shape != batch.active.shape:
        raise ValueError("One advantage per decision and rollout required")
    anchor = batch.outcome.get("anchor")
    count = batch.active.sum().clamp_min(1)
    memory = None
    total = batch.mean.new_zeros(4)
    n = len(batch.mean)
    horizon = min(horizon, max(1, 8192 // len(batch.active[0])))
    with torch.set_grad_enabled(grad):
        for start in range(0, n, horizon):
            stop = min(start + horizon, n)
            context = actor.context(batch.condition, batch.state[0])
            predictions = []
            for t in range(start, stop):
                pred, memory = actor(batch.state[t], context, memory)
                predictions.append(pred)
            current = torch.stack(predictions)
            sl = slice(start, stop)
            mask = batch.active[sl]
            old = batch.mean[sl]
            weights = adv if adv.ndim == 1 else adv[sl]
            loss, kl, clip = surrogate(
                current, old, batch.noise[sl], batch.sigma, weights
            )
            if anchor is not None:
                # Keep old skills on actual visits. No control is added to the simulator.
                drift = (current - anchor[sl]) / batch.sigma
                loss = (
                    loss + 0.5 * drift.square().sum(-1) * batch.outcome["anchor_weight"]
                )
            change = (current - old).square().mean(-1)
            metrics = torch.stack(
                [(x * mask).sum() / count for x in (loss, kl, clip, change)]
            )
            if grad:
                metrics[0].backward()
            total += metrics.detach()
            memory = memory.detach()
    if not torch.isfinite(total).all():
        raise FloatingPointError("Invalid replay")
    return total


def trainable(actor):
    return {n: p for n, p in actor.named_parameters() if p.requires_grad}


class LayerwiseAdam(torch.optim.Optimizer):
    """LAMB without weight decay, one trust ratio per parameter tensor.

    Normalize the direction *before* rounding a small step into fp32 weights.
    The relative step is still subject to the same policy KL and replay test.
    See You et al., arXiv:1904.00962, algorithm 2.
    """

    def __init__(self, params, lr):
        if not 0 < lr < 1:
            raise ValueError("Expected a relative step between zero and one")
        super().__init__(params, {"lr": lr, "betas": (0.9, 0.999), "eps": 1e-8})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(
                        step=0,
                        exp_avg=torch.zeros_like(p),
                        exp_avg_sq=torch.zeros_like(p),
                    )
                state["step"] += 1
                step = state["step"]
                m = state["exp_avg"].lerp_(p.grad, 1 - b1)
                v = state["exp_avg_sq"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = (v / (1 - b2**step)).sqrt_().add_(group["eps"])
                direction = (m / (1 - b1**step)).div_(denom)
                pn, dn = p.norm(), direction.norm()
                ratio = torch.where(
                    (pn > 0) & (dn > 0),
                    pn / dn.clamp_min(torch.finfo(p.dtype).tiny),
                    1.0,
                )
                p.add_(direction.mul_(ratio), alpha=-group["lr"])
        return loss


def optimize(actor, optimizer, batch, *, epochs=2, max_kl=0.025, horizon=8):
    """PPO with a measured trust region on pre-clipping action distributions."""
    if not batch.sigma or not 0 < max_kl < 1 or epochs < 1 or horizon < 1:
        raise ValueError("Invalid PPO update")
    params = trainable(actor)

    def snapshot():
        return {k: p.detach().clone() for k, p in params.items()}

    initial = snapshot()
    accepted = 0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        stats = replay(actor, batch, grad=True, horizon=horizon)
        if not accepted and stats[1].item() > 1.0e-5:
            raise ValueError("Old-action probabilities do not replay at the warm start")
        if stats[1].item() >= max_kl * 0.95:
            break
        if any(p.grad is None for p in params.values()):
            raise RuntimeError(
                "Disconnected muscle weights: "
                + str([k for k, p in params.items() if p.grad is None])
            )
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        before = initial if not accepted else snapshot()
        # Restore Adam's moments and step count as well as parameters when
        # no fraction of a proposed step is admissible.
        old_opt = deepcopy(optimizer.state_dict())
        optimizer.step()
        candidate = replay(actor, batch, grad=False, horizon=horizon)
        # A single accepted update includes all passes over the same rollout.
        # Backtrack in parameter space, recomputing the entire sequence.
        fraction = 1.0
        with torch.no_grad():
            for _ in range(8):
                if (
                    candidate[1].item() <= max_kl
                    and candidate[0].item() <= stats[0].item() + 1.0e-7
                ):
                    break
                frac = min(
                    0.5, 0.75 * (max_kl / max(1.0e-10, candidate[1].item())) ** 0.5
                )
                fraction *= frac
                for k, p in params.items():
                    p.lerp_(before[k], 1.0 - frac)
                candidate = replay(actor, batch, grad=False, horizon=horizon)
            else:
                for k, p in params.items():
                    p.copy_(before[k])
                optimizer.load_state_dict(old_opt)
                break
        del old_opt
        if fraction < 0.5:
            for group in optimizer.param_groups:
                group["lr"] *= max(0.02, 1.5 * fraction)
        elif candidate[1].item() < 0.15 * max_kl:
            for group in optimizer.param_groups:
                group["lr"] *= 1.4
        accepted += 1
    with torch.no_grad():
        final = replay(actor, batch, grad=False, horizon=horizon)
        diff = {k: float((p - initial[k]).norm()) for k, p in params.items()}
        return {
            "epochs_accepted": accepted,
            "kl": final[1].item(),
            "clip": final[2].item(),
            "loss": final[0].item(),
            "command_rms": final[3].sqrt().item(),
            "lr": optimizer.param_groups[0]["lr"],
            "change": diff,
        }
