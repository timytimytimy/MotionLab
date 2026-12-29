"""Supervised recurrent training on time-major sequences. No simulation code."""

import torch
from motionlab.infra.sequences import recurrent_call


def imitation(actor, batch, *, vectorized=True):
    state, initial, condition, command, mask = batch
    ctx = actor.context(condition, initial)
    pred, _ = recurrent_call(actor, state, ctx, None, vectorized=vectorized)
    # A complete example and a short recovery each receive one trajectory vote.
    mse = (pred - command).square().mean(-1)
    weights = mask / mask.sum(0, keepdim=True).clamp_min(1)
    return (mse * weights).sum(0).mean()


def fit_step(actor, optimizer, batch, *, vectorized=True):
    optimizer.zero_grad(set_to_none=True)
    loss = imitation(actor, batch, vectorized=vectorized)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def validate_actor(actor, batch):
    state, initial, condition, command, mask = batch
    pred, _ = actor.sequence(state, actor.context(condition, initial))
    if not torch.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
        raise FloatingPointError("Invalid excitation")
    diff = (pred - command)[mask]
    return dict(
        rms=float(diff.square().mean().sqrt()),
        max_abs=float(diff.abs().max()),
        first_rms=float((pred[0] - command[0]).square().mean().sqrt()),
    )
