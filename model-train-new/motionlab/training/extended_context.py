"""Add physically verified examples without changing old response directions."""

import torch
from torch import nn


@torch.no_grad()
def factor_update(protected, new, residual, rank, ridge):
    """Compress a multi-output ridge fit after removing the old row span."""
    if (
        new.ndim != 2
        or not len(new)
        or protected.ndim != 2
        or new.shape[1] != protected.shape[1]
        or residual.shape[0] != len(new)
        or rank < 1
        or not 0 < ridge <= 1.0
    ):
        raise ValueError("Invalid update")
    _, s, v = torch.linalg.svd(protected, full_matrices=False)
    base = v[s > s[0] * 1.0e-11]
    free = new - (new @ base.T) @ base
    # Work on the sample Gram instead of storing a new full matrix per movement.
    targets = residual.flatten(1)
    gram = targets @ targets.T
    w, u = torch.linalg.eigh(gram)
    k = min(rank, len(new))
    r = u[:, -k:]
    h = free @ free.T
    penalty = ridge * torch.diagonal(h).mean()
    if penalty <= 0:
        raise ValueError("No observable variation after protecting existing conditions")
    proj = free.T @ torch.linalg.solve(
        h + penalty * torch.eye(len(h), device=h.device, dtype=h.dtype), r
    )
    proj = proj - base.T @ (base @ proj)
    out = r.T @ targets
    if not torch.isfinite(proj).all() or not torch.isfinite(out).all():
        raise ValueError("Nonfinite learned coefficients")
    return proj, out.reshape(k, *residual.shape[1:])


@torch.no_grad()
def extend_static(
    net, memory, protected, incoming, states, actions, *, rank=40, ridge=1.0e-6
):
    """Inputs contain the old coordinates followed by a new measured feature block."""
    n = len(net.origin)
    if (
        net.knots is not None
        or net.phase.numel()
        or net.response_context is not None
        or net.nominal is None
        or net.expected is None
        or net.encoder.shape[0] != n
        or incoming.shape[1] <= n
        or len(states) != len(incoming)
        or states.shape[:2] != actions.shape[:2]
        or states.shape[1] != len(memory)
        or not torch.isfinite(actions).all()
        or not ((actions >= 0) & (actions <= 1)).all()
    ):
        raise ValueError("Incompatible episode or feature coordinates")
    body = net.body
    prior = torch.cat(
        [
            torch.ones_like(memory[:, :1]),
            torch.cat([torch.zeros_like(memory[:1]), memory[:-1]]),
        ],
        1,
    )
    target = torch.cat(
        [
            (states[..., body.indices] - body.center) / body.scale
            - memory @ net.expected,
            actions - memory @ net.nominal,
        ],
        -1,
    )

    def existing(x):
        readout = net.readout.reshape(net.encoder.shape[1], len(prior[0]), -1)
        return (net.encode(x[:, :n]) @ (prior @ readout).flatten(1)).reshape(
            -1, *target.shape[1:]
        )

    old = existing(incoming)
    residual = target - old
    extra = incoming.shape[1] - n
    origin = torch.cat([net.origin, protected[0, n:]])
    # Numerical scale of the two feature blocks is kept independent of rank.
    units = torch.cat([net.units, torch.ones_like(origin[n:])])
    w, y = factor_update(
        (protected - origin) / units, (incoming - origin) / units, residual, rank, ridge
    )
    deltas = torch.linalg.pinv(prior, rtol=1.0e-10) @ y
    contamination = (
        (((protected - origin) / units @ w) @ (prior @ deltas).flatten(1)).abs().max()
    )
    diff = (((incoming - origin) / units @ w) @ (prior @ deltas).flatten(1)).reshape_as(
        residual
    )
    if not torch.isfinite(contamination) or contamination > 1.0e-7:
        raise ValueError("Original examples were not protected")
    net.origin = origin
    net.units = units
    net.projection = nn.Parameter(net.origin.new_empty((len(origin), 0)))
    net.encoder = nn.Parameter(
        torch.cat([torch.nn.functional.pad(net.encoder, (0, 0, 0, extra)), w], dim=1)
    )
    net.readout = nn.Parameter(torch.cat([net.readout, deltas.flatten(0, 1)], dim=0))
    return dict(
        max_old=float(contamination),
        before_rms=float(residual.square().mean().sqrt()),
        after_rms=float((diff - residual).square().mean().sqrt()),
        added=len(y),
    )
