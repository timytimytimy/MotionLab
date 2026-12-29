"""Estimate physical disturbance propagation at states reached by a student.

Only observations from identical commands on separate states are paired.
A sampled or a failed action is never an expert label.
"""

import numpy as np
import torch

from motionlab.infra.continuations import PairedContinuations


def projected(delta, idx, scale, axes):
    return torch.cat(
        [
            delta[:, idx] / scale,
            (delta[:, -axes.shape[1] :, None] * axes).sum(1) / 0.18,
        ],
        1,
    )


@torch.no_grad()
def collect(
    world,
    reference,
    control,
    intervals,
    action,
    axes,
    groups,
    sensors,
    radius,
    noise,
    fail,
    deviation,
):
    """action(state, reset, source) owns the inference path and its memory.

    Each record contains an initial state deviation and the counterfactual
    next deviation from applying a common nominal command, after physical
    validation of both sides. Invalid samples remain masked, including the
    first decision of a restarted branch.
    """
    t, n, d = reference.shape
    if (
        len(noise) != t
        or len(intervals) != t
        or len(control) != t
        or noise.shape[1] % n
        or len(groups) != n
    ):
        raise ValueError("Mismatched schedule")
    ops = PairedContinuations(world, n, noise.shape[1] // n)
    ids = ops.subjects
    g = groups[ids]
    idx, scale = sensors
    width = world.m.nq + world.m.nv + world.m.na
    fresh = torch.ones(len(ids), device=reference.device, dtype=torch.bool)
    current = reference[0, ids]
    rows = []
    for i in range(t):
        now = reference[i]
        current = torch.where(fresh[:, None], now[ids], current)
        obs = torch.cat([now, current])[:, :width]
        proposal = action(obs, fresh, ids)
        noisy = (proposal.to(noise) + noise[i]).clamp(0, 1)
        start_delta = current[:, :width] - now[ids, :width]
        (base, continued, other), (s0, s1, s2) = ops.branch(
            now, current, control[i], noisy, intervals[i]
        )
        j = min(i + 1, t - 1)
        x = projected(start_delta, idx, scale, axes[g, i])
        y = projected(other[:, :width] - base[ids, :width], idx, scale, axes[g, j])

        def bad(s, state):
            return (
                fail(s).any(1)
                | ~torch.isfinite(s).all((1, 2))
                | ~torch.isfinite(state).all(1)
            )

        illegal = bad(s0, base)[ids] | bad(s2, other)
        valid = ~(fresh | illegal)
        active = ~(bad(s1, continued) | bad(s0, base)[ids])
        dist = deviation(continued[:, :width] - base[ids, :width])
        rows.append(
            (
                torch.where(valid[:, None], x, 0.0),
                torch.where(valid[:, None], y, 0.0),
                valid,
                fresh,
                illegal,
                active,
            )
        )
        fresh = ~active | (dist >= radius[ids, j])
        current = continued
    names = ("X", "Y", "valid", "fresh", "invalid", "active")
    data = {
        name: torch.stack(values).cpu().numpy()
        for name, values in zip(names, zip(*rows, strict=True), strict=True)
    }
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite transition data")
    return data


def merge_transitions(base, x, y, keep):
    """Append paired measurements with the same leverage cap as native visits."""
    if (
        x.shape != y.shape
        or x.ndim != 3
        or x.shape[:2] != keep.shape
        or keep.dtype != np.bool_
        or x.shape[::2] != base["X"].shape[::2]
        or not keep.any()
    ):
        raise ValueError("Invalid or empty transition set")
    if not np.isfinite(x[keep]).all() or not np.isfinite(y[keep]).all():
        raise ValueError("Nonfinite valid transitions")
    a = np.where(keep[..., None], x, 0.0)
    b = np.where(keep[..., None], y, 0.0)
    norm = np.linalg.norm(base["X"], axis=-1)
    radius = np.median(norm[norm > 0])
    gain = radius / np.maximum(radius, np.linalg.norm(a, axis=-1, keepdims=True))
    return dict(
        base,
        X=np.concatenate((base["X"], gain * a), axis=1),
        Y=np.concatenate((base["Y"], gain * b), axis=1),
    )
