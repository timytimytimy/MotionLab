"""Validate the learned state transition on held-out physical branches.

This is training-only model identification. The final actor receives neither a
local dynamics model nor access to simulated counterfactuals.
"""

import numpy as np

from motionlab.data.feedback import estimate_transition, local_policy


def regularization(data, n_impulses, mode, *, device=None):
    x, y = data["X"], data["Y"]
    if (
        x.shape != y.shape
        or x.ndim != 3
        or len(x) == 0
        or not 0 < n_impulses <= x.shape[1] - 3
    ):
        raise ValueError("Need physical impulses and held-out student branches")
    # Keep every time point of a given replica on the same side. No pre-specified
    # evaluation subject, reference, or target score enters this model selection.
    reserved = np.arange(n_impulses, x.shape[1], 3)
    training = np.ones(x.shape[1], bool)
    training[reserved] = False
    grid = np.logspace(-8, -1, 8)
    if device is None:
        losses = []
        for ridge in grid:
            a = estimate_transition(x[:, training], y[:, training], ridge, False)
            residual = x[:, reserved] @ a - y[:, reserved]
            losses.append(np.sum(residual**2, axis=2))
        losses = np.array(losses)
    else:
        from motionlab.training.regression import ridge_errors
        losses = ridge_errors(x, y, reserved, grid, device)
    if not np.all(np.isfinite(losses)):
        raise ValueError("Nonfinite validation transition")
    score = losses.sum(1)
    best = score.mean(1).argmin()
    if mode == "cv":
        reg = float(grid[best])
    elif mode == "uncertainty":
        # Pick the simplest response within one standard error of best risk.
        # Compare *paired* errors on the same student branches.
        delta = losses - np.take_along_axis(
            losses, losses.mean(2).argmin(0)[None, :, None], axis=0
        )
        allowed = delta.mean(2) <= delta.std(2, ddof=1) / np.sqrt(len(reserved))
        choice = len(grid) - 1 - np.argmax(allowed[::-1], axis=0)
        reg = grid[choice][:, None, None]
    else:
        raise ValueError("Unknown regularization selection")
    return reg, dict(
        regression=mode,
        held_out_lanes=len(reserved),
        ridge_grid=grid.tolist(),
        residual_norm=np.sqrt(score.sum(1)).tolist(),
        ridge=np.asarray(reg).ravel().tolist(),
    )


def identify(data, n_impulses, mode, *, device=None):
    reg, report = regularization(data, n_impulses, mode, device=device)
    gain = local_policy(data, ridge=reg)
    norm = np.linalg.norm(gain, axis=(1, 2))
    report.update(max_gain=float(norm.max()), typical_gain=float(np.median(norm)))
    return gain, report
