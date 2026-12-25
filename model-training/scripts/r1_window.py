"""Piecewise differentiable physical-depth proxy. No hard success label."""

import torch


def window(depth, span, history, reached, prev, gamma, terminal):
    """History stores the preceding dwell-1 signed minima, oldest first.
    Initialize with -inf. Detach only at rollout boundaries.
    """
    if (
        depth.ndim != 2
        or depth.shape[1] != 2
        or history.ndim != 2
        or history.shape[1] < 1
        or history.shape[0] != depth.shape[0]
        or any(x.shape != depth.shape[:1] for x in (span, reached, prev, terminal))
        or reached.dtype != torch.bool
        or terminal.dtype != torch.bool
        or not 0 < gamma <= 1
    ):
        raise ValueError("state shape")
    if (
        not torch.isfinite(depth).all()
        or not torch.isfinite(prev).all()
        or not torch.isfinite(span).all()
        or (span <= 0).any()
        or (history.isnan() | history.isposinf()).any()
    ):
        raise ValueError("nonfinite")
    trail = torch.cat((history, depth.amin(-1, keepdim=True)), -1)
    reached = reached | (trail.amin(-1) >= 0)
    # At transition both depth errors vanish. Avoid rewarding added depth.
    fraction = (-depth / span[:, None]).clamp(0, 1)
    phi = torch.where(reached, 1 + fraction.amin(-1), 1 - fraction.amax(-1))
    phi = torch.where(terminal, 0.0, phi)
    return (
        torch.where(terminal[:, None], -torch.inf, trail[:, 1:]),
        reached & ~terminal,
        phi,
        gamma * phi - prev,
    )
