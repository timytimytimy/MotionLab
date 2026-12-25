"""Imagined progress diagnostic. Do not add to the discrete event score."""

import torch


def advance(depth, memory, previous_phi, span, gamma, terminal):
    """depth [B,2]: signed margins; span [B]: entry minus standing depth."""
    if (
        depth.ndim != 2
        or depth.shape[1] != 2
        or any(
            x.shape != depth.shape[:1] for x in (span, memory, previous_phi, terminal)
        )
        or terminal.dtype != torch.bool
        or not 0 < gamma <= 1
    ):
        raise ValueError("invalid batch")
    if (
        not torch.isfinite(previous_phi).all()
        or not torch.isfinite(depth).all()
        or not torch.isfinite(span).all()
        or (span <= 0).any()
        or not torch.isfinite(memory).all()
        or ((memory < 0) | (memory > 1)).any()
    ):
        raise ValueError("invalid progress")
    # Smooth bounded closeness, centered halfway down. Both sides must descend,
    # and both must return. Memory is a running maximum, never a frame sum.
    z = torch.sigmoid(8 * (depth / span[:, None] + 0.5))
    reached = torch.maximum(memory, z.prod(-1))
    phi = reached * (1 + (1 - z).prod(-1))
    phi = torch.where(terminal, 0.0, phi)
    return torch.where(terminal, 0.0, reached), phi, gamma * phi - previous_phi


def drift(offset_m, sigma_m):
    if not 0 < sigma_m < float("inf"):
        raise ValueError("sigma")
    return -torch.expm1(-0.5 * (offset_m / sigma_m).square())
