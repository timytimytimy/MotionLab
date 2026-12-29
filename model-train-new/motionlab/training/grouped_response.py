"""Regularized correction learning with whole-subject cross-validation."""

import numpy as np


def deleted_errors(u, fit, y, subject):
    """(I-H_gg)^-1 residuals remove every observation of the same subject."""
    r = y - (u * fit[:, None, :]) @ (u.T @ y)
    out = np.empty_like(r)
    _, ids, counts = np.unique(subject, return_inverse=True, return_counts=True)
    for size in np.unique(counts):
        index = np.stack(
            [np.flatnonzero(ids == g) for g in np.flatnonzero(counts == size)]
        )
        rows = u[index]
        if size == 1:
            ix = index[:, 0]
            out[:, ix] = r[:, ix] / (1 - fit @ (u[ix] ** 2).T)[:, :, None]
        else:
            block = (rows[None] * fit[:, None, None, :]) @ rows.transpose(0, 2, 1)
            out[:, index] = np.linalg.solve(np.eye(size) - block, r[:, index])
    return out


def grouped_response(x, y, groups):
    """Estimate a signed change in the neural feedback head. Reject harmful predictions."""
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or groups.shape != (len(x),):
        raise ValueError("Missing sample or subject labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite correction")
    no = np.zeros((y.shape[1], x.shape[1]))
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(counts) < 3:
        return no, 0.0
    amp = np.linalg.norm(x, axis=1)
    scale = np.median(amp)
    if scale == 0:
        return no, 0.0
    norm = np.maximum(amp, scale) * np.sqrt(counts[ids])
    x, y = x / norm[:, None], y / norm[:, None]
    u, w, vh = np.linalg.svd(x, full_matrices=False)
    penalty = np.logspace(-4, 1, 9)
    fit = (w * w) / (w * w + penalty[:, None])
    loo = deleted_errors(u, fit, y, groups)
    score = np.mean(loo**2, axis=(1, 2))
    best = score.argmin()
    if score[best] >= np.mean(y * y):
        return no, 0.0
    k = (vh.T * (w / (w * w + penalty[best]))) @ (u.T @ y)
    return k.T, float(penalty[best])
