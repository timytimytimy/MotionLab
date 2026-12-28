"""Strict squat success, failure and credit. This module never advances a world."""

import numpy as np
import torch

from motionlab.body.physics import independent, mj

MEASUREMENT_WIDTH = 12


def control_intact(measures):
    """Unchanged task and support gates, independent of the joint residual."""
    ok = (measures[..., :2].abs().amax(-1) < 30) & (measures[..., 3] < 30)
    ok &= (measures[..., 9] >= 0.7) & (measures[..., 10] > 0)
    return ok & (measures[..., 11] < 1)


def strict_terminal(measures):
    """The environment's irreversible terminal mask for the strict experiment.

    Recoverable limit experiments may only use the full physical history.
    """
    return ~(control_intact(measures) & (measures[..., 8] >= 0))


def limit_scales(m):
    """Conservative diagnostic scales, not an anatomical or numerical allowance."""
    ids = independent(m)
    dt = m.opt.timestep
    tau, width = m.jnt_solref[ids, 0], m.jnt_solimp[ids, 2]
    if (
        not np.all(m.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE)
        or not np.all(m.jnt_limited[ids])
        or np.any(m.jnt_margin[ids] != 0)
        or min(tau) < dt
        or min(width) <= 0
    ):
        raise ValueError("Expected limited hinges with positive solver time constants")
    return float(np.rad2deg(min(width))), int(np.floor(min(tau) / dt))


def substep_clearance(world):
    trace = world.joint_trace
    if trace is None:
        raise ValueError("Enable per-substep monitoring")
    if world.engine == "native":
        lo, hi = torch.from_numpy(world.m.jnt_range[world.idx].T)
    else:
        lo, hi = world.lo, world.hi
    return torch.rad2deg(torch.minimum(trace - lo, hi - trace).amin(-1))


def recovered_ticks(clearance, intact, width_deg, max_steps):
    """Only retain short, fully re-entered excursions for *learning*.

    clearance is (ticks, lanes, five substeps) in degrees. Every contiguous
    excursion must return inside before another task failure. A sustained or
    large violation vetoes the entire event, including a small first sample.
    A new event in the same tick must independently qualify.
    """
    if (
        clearance.shape != (*intact.shape, 5)
        or intact.ndim != 2
        or intact.dtype != torch.bool
        or width_deg <= 0
        or max_steps < 1
    ):
        raise ValueError("Invalid joint event history")
    n, lanes = intact.shape
    residual = clearance.transpose(1, 2).reshape(n * 5, lanes)
    live = intact.repeat_interleave(5, dim=0)
    index = torch.arange(n * 5, device=residual.device)[:, None]
    over = residual < 0
    begin = torch.where(~over, index + 1, 0).cummax(0).values

    def upcoming(mask):
        t = torch.where(mask, index, n * 5)
        return t.flip(0).cummin(0).values.flip(0)

    end = upcoming(~over)
    bad = (residual < -width_deg) | ~live | ~torch.isfinite(residual)
    previous = torch.where(bad, index, -1).cummax(0).values
    micro = (
        over & (previous < begin) & (end < upcoming(bad)) & (end - begin <= max_steps)
    )
    admissible = (~over | micro).reshape(n, 5, lanes).all(1)
    return admissible & (clearance.amin(2) < 0)


def credit(measures, goal, *, recovered=None):
    """Terminal return of the original PPO experiment, respecting failure masks.

    Column order: COM delta XYZ (mm), foot drift (mm), both knee angles
    (degrees), both hip-minus-knee heights (mm), minimum clearance (degrees),
    head height (m), minimum bilateral and maximum other support (N).
    After a violation only the preceding physical prefix and its length count.
    """
    period, lanes, d = measures.shape
    if period <= 50 or d != MEASUREMENT_WIDTH:
        raise ValueError("Incomplete episode measurements")
    z = measures[:, :, 2]
    knees = measures[:, :, 4:6]
    if recovered is not None:
        if recovered.shape != z.shape or recovered.dtype != torch.bool:
            raise ValueError("Invalid recovery mask")
        valid = control_intact(measures) & ((measures[:, :, 8] >= 0) | recovered)
    else:
        valid = ~strict_terminal(measures)
    live = valid.to(torch.int32).cummin(0).values.bool()
    length = live.sum(0)
    depth, peak = z.masked_fill(~live, -torch.inf).max(0)
    depth = torch.where(length > 0, depth, 0.0)
    tail = z[-50:].abs().amax(0)
    speed = torch.diff(z[-51:], dim=0).abs().amax(0) * 100.0
    error = (knees[-50:] - knees[0]).abs().amax((0, 2))
    low = measures[peak, torch.arange(lanes, device=z.device)]
    bottom = low[:, 6:8].amax(1)
    return_ok = (tail <= 10) & (speed < 60) & (error < 5)
    stood = (length == period) & (peak > 0) & (peak < period - 50) & return_ok
    stood &= ((low[:, 4:6] - knees[0]) > 15).all(1)
    margin = measures[:, :, 8].amin(0)
    # Never turn a recovered episode into a certified success.
    hit = stood & (depth >= goal) & (depth <= goal + 5.0) & (bottom < 0) & (margin >= 0)
    value = -torch.sqrt(1 + ((depth - goal - 2.5) / 2).square())
    value = value - (tail / 12 + speed / 100 + error / 7).clamp_max(25) + 3 * stood
    value = value - ((0.12 - margin) * 6).clamp(0, 15) + 1.5 * (hit & (margin > 0))
    # Failed trajectories have the same prefix-only return as repeated_credit.
    partial = torch.minimum(
        -torch.sqrt(1 + ((depth - goal - 2.5) / 2).square()),
        -30.0 - 20.0 * (1.0 - length / period),
    )
    score = torch.where(length == period, value, partial)
    return {
        "score": score,
        "valid": length,
        "hit": hit,
        "depth": depth,
        "margin": margin,
        "bilateral": bottom < 0,
        "returned": return_ok & (length == period),
    }


def terminal(hit, depth, valid, period, goal, height, speed, knee):
    """One complete rep earns one point. All auxiliary terms sum to <=0.2."""
    progress = (depth / goal).clamp(0, 1)
    precision = torch.exp(-(depth - goal - 2.5).abs() / 10.0)
    recovery = torch.exp(-(height / 10.0 + speed / 60.0 + knee / 5.0) / 3.0)
    # Never read tail quality from an invalid suffix, even if it looks stable.
    tail = torch.where(valid == period, recovery, 0.0)
    return (
        hit.float()
        + 0.05 * progress
        + 0.03 * precision
        + 0.06 * valid / period
        + 0.06 * progress * tail
    )


def temporal_credit(measures, valid, goal, block, discount=0.9):
    """Discounted changes in progress, balance and braking at future decisions.

    Compute only on the valid prefix. Include the event that ended the episode.
    Timing is inferred from the body's own past peak, never from a pose script.
    """
    ticks, _lanes, _ = measures.shape
    grid = torch.arange(0, ticks, block, device=measures.device)
    ends = (grid + block).clamp(max=ticks)
    seen = ends[:, None] <= valid
    failed = (grid[:, None] <= valid) & ~seen
    z = measures[:, :, 2]
    end_z = z[ends - 1]
    peak = z.cummax(0).values[ends - 1].clamp_min(0)
    approach = (peak / goal).clamp(max=1)
    ascent = ((peak - end_z) / goal).clamp(0, 1)
    # Vertical COM change in mm per 40 ms. A fast descent near depth
    # is worse than a controlled reversal. No commanded joint velocities.
    start_z = torch.cat((torch.zeros_like(end_z[:1]), end_z[:-1]))
    descent = ((end_z - start_z) / 20.0).clamp(0.0, 1.0)
    drift = measures[ends - 1, :, :2].abs().amax(-1) / 30.0
    slip = measures[ends - 1, :, 3] / 30.0
    imbalance = (drift.square() + slip.square()).clamp(max=2.0) / 2
    knee = (measures[ends - 1, :, 4:6] - measures[0, :, 4:6]).abs().amax(-1)
    restored = ascent * torch.exp(-knee / 5.0)
    potential = (
        0.4 * approach
        + 0.35 * ascent
        + 0.25 * restored
        - 0.18 * imbalance
        - 0.10 * approach.pow(4) * descent
    )
    before = torch.cat((torch.zeros_like(potential[:1]), potential[:-1]))
    delta = torch.where(seen, potential - before, 0.0) - 0.25 * failed
    # Only future changes are credited to each decision. Build the triangular
    # discount matrix on-device. A stopped lane contributes zero thereafter.
    d = torch.arange(len(grid), device=grid.device)
    distance = d[None, :] - d[:, None]
    matrix = discount ** distance.clamp_min(0).to(delta.dtype)
    return matrix.triu() @ delta


def score_rollout(world, values, goal, clearances=None):
    """An optional learning prefix can never alter the official success label."""
    outcome = credit(values, goal)
    if clearances is None:
        return outcome
    residual = torch.stack(clearances)
    if not torch.allclose(values[:, :, 8], residual.amin(2), atol=1e-5, rtol=1e-5):
        raise ValueError("Substep and ordinary joint clearance disagree")
    recover = recovered_ticks(residual, control_intact(values), *limit_scales(world.m))
    updated = credit(values, goal, recovered=recover)
    if not torch.equal(updated["hit"], outcome["hit"]):
        raise AssertionError("Learning masks cannot change official success")
    updated["strict_valid"] = outcome["valid"]
    return updated


def describe(batch, indices):
    o = batch.outcome
    ok = o["hit"]
    count = len(ok) // 2
    return {
        "episodes": len(ok),
        "hits": int(ok.sum()),
        "useful_decisions": int(batch.active.sum()),
        "valid_ticks": int(o["valid"].sum()),
        "strict_ticks": int(o.get("strict_valid", o["valid"]).sum()),
        "restored_episodes": int(
            (o["valid"] > o.get("strict_valid", o["valid"])).sum()
        ),
        "paired_changes": int((ok[:count] != ok[count:]).sum()),
        "return": float(o["score"].mean()),
        "mean_depth": float(o["depth"].mean()),
        "reached": int((o["depth"] >= 400.0).sum()),
        "condition_ids": indices[:count].tolist(),
        "pair_hits": (ok[:count].int() + ok[count:].int()).tolist(),
    }


def check_task(meta):
    if meta["period"] != 461 or meta["block"] != 4 or meta["goal"] != 400:
        raise ValueError("Unexpected training task")
