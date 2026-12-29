"""Batched validation loss for a family of linear predictors (CPU or CUDA)."""

import torch
import numpy as np


@torch.no_grad()
def ridge_errors(x, y, validation, penalties, device="cpu", rows=64):
    """Fit all penalties from shared sufficient statistics. Keep grouped rows intact."""
    if (
        x.ndim != 3
        or y.ndim != 3
        or x.shape[:2] != y.shape[:2]
        or rows <= 0
        or len(validation) == 0
        or len(validation) >= x.shape[1]
        or len(penalties) == 0
    ):
        raise ValueError("Invalid validation or input matrix")
    ids = np.asarray(validation)
    if (
        ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= x.shape[1]
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Invalid validation indices")
    if not np.isfinite(penalties).all() or np.min(penalties) <= 0:
        raise ValueError("Expected positive regularization")
    val = torch.as_tensor(ids, device=device, dtype=torch.long)
    train = torch.as_tensor(np.delete(np.arange(x.shape[1]), ids), device=device)
    shift = torch.as_tensor(penalties, device=device, dtype=torch.float64)[
        :, None, None, None
    ]
    blocks = []
    for k in range(0, len(x), rows):
        a, b = [
            torch.as_tensor(m[k : k + rows], device=device, dtype=torch.float64)
            for m in (x, y)
        ]
        u = a.index_select(1, train)
        gram = u.mT @ u
        cross = u.mT @ b.index_select(1, train)
        # Reuse one factorization per problem across all candidate penalties.
        values, vectors = torch.linalg.eigh(gram)
        weights = (vectors.mT @ cross) / (values[..., None] + shift)
        residual = (a.index_select(1, val) @ vectors) @ weights - b.index_select(1, val)
        blocks.append(residual.square().sum(-1))
    return torch.cat(blocks, 1).cpu().numpy()
