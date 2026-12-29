"""Recurrent PPO and KL-protected updates. This code does not own any physics or task rules."""

from copy import deepcopy

import torch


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


def replay(actor, batch, *, grad, horizon=8, vectorized=False):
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
    memory = last_prediction = None
    total = batch.mean.new_zeros(4)
    n = len(batch.mean)
    horizon = min(horizon, max(1, 8192 // len(batch.active[0])))
    with torch.set_grad_enabled(grad):
        for start in range(0, n, horizon):
            stop = min(start + horizon, n)
            context = actor.context(batch.condition, batch.state[0])
            if hasattr(actor, "replay_window"):
                if "executed" not in batch.outcome:
                    raise ValueError(
                        "PPO replay needs the actual issued command history"
                    )
                current, history = actor.replay_window(
                    batch.state, context, batch.outcome["executed"], start, stop
                )
            elif vectorized:
                from motionlab.training.sequences import recurrent_call

                current, history = recurrent_call(
                    actor, batch.state[start:stop], context, memory
                )
                memory = history[-1]
            else:
                predictions = []
                states = []
                for t in range(start, stop):
                    pred, memory = actor(batch.state[t], context, memory)
                    predictions.append(pred)
                    if batch.replay_terms is not None:
                        states.append(memory)
                current = torch.stack(predictions)
                if batch.replay_terms is not None:
                    history = torch.stack(states)
            sl = slice(start, stop)
            mask = batch.active[sl]
            old = batch.mean[sl]
            weights = adv if adv.ndim == 1 else adv[sl]
            if batch.replay_terms is None:
                loss, kl, clip = surrogate(
                    current, old, batch.noise[sl], batch.sigma, weights
                )
            else:
                loss, kl, clip = batch.replay_terms(
                    batch,
                    sl,
                    current,
                    history,
                    weights,
                    last_prediction,
                )
                last_prediction = current[-1:].detach()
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
            if memory is not None:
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


def optimize(
    actor, optimizer, batch, *, epochs=2, max_kl=0.025, horizon=8, vectorized=False
):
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
        stats = replay(actor, batch, grad=True, horizon=horizon, vectorized=vectorized)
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
        candidate = replay(
            actor, batch, grad=False, horizon=horizon, vectorized=vectorized
        )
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
                candidate = replay(
                    actor, batch, grad=False, horizon=horizon, vectorized=vectorized
                )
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
        final = replay(actor, batch, grad=False, horizon=horizon, vectorized=vectorized)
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
