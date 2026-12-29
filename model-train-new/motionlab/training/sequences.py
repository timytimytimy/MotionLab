"""Supervised recurrent training on time-major sequences. No simulation code."""

import torch


def recurrent_call(actor, state, context, memory, *, vectorized=True):
    """A network may offer a fused causal forward, with a per-step fallback."""
    if vectorized and hasattr(actor, "sequence"):
        return actor.sequence(state, context, memory)
    values, history = [], []
    for obs in state:
        pred, memory = actor(obs, context, memory)
        values.append(pred)
        history.append(memory)
    return torch.stack(values), torch.stack(history)


def predict(actor, batch, vectorized=True):
    state, initial, condition, command, mask, *recorded = batch
    ctx = actor.context(condition, initial)
    if hasattr(actor, "replay_window"):
        # For a correction the label differs from the command that generated
        # the next state. Only the latter is allowed into the next token.
        issued = recorded[0] if recorded else command
        return actor.sequence(state, ctx, executed=issued)[0]
    return recurrent_call(actor, state, ctx, None, vectorized=vectorized)[0]


def imitation(actor, batch, *, vectorized=True, contribution=None):
    command, mask = batch[3:5]
    pred = predict(actor, batch, vectorized)
    # A complete example and a short recovery each receive one trajectory vote.
    mse = (pred - command).square().mean(-1)
    weights = mask / mask.sum(0, keepdim=True).clamp_min(1)
    losses = (mse * weights).sum(0)
    if contribution is None:
        return losses.mean()
    if contribution.shape != losses.shape:
        raise ValueError("One weight per trajectory")
    return (losses * contribution).sum() / contribution.sum().clamp_min(1e-12)


def fit_step(actor, optimizer, batch, *, vectorized=True, contribution=None):
    optimizer.zero_grad(set_to_none=True)
    loss = imitation(actor, batch, vectorized=vectorized, contribution=contribution)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def validate_actor(actor, batch):
    command, mask = batch[3:5]
    pred = predict(actor, batch)
    if not torch.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
        raise FloatingPointError("Invalid excitation")
    diff = (pred - command)[mask]
    return dict(
        rms=float(diff.square().mean().sqrt()),
        max_abs=float(diff.abs().max()),
        first_rms=float((pred[0] - command[0]).square().mean().sqrt()),
    )
