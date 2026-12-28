"""Counterfactual scoring of the same, unmodified 2 ms muscle trajectories.

The physics always retains its original stops. No counterfactual score is
an official success. Inspect excursion duration and recovery before proposing
a change to the learning mask. Data after a loss of control are diagnostic.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.physics import independent, mj
from motionlab.body.resets import load_starts
from motionlab.body.subjects import build
from motionlab.data.cohort import training
from motionlab.infra.native import NativeWorld
from motionlab.models.policies import load_policy
from motionlab.tasks.squat import credit


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else len(mask)


def excursion(q, lo, hi):
    """Rows are consecutive 2 ms substeps; columns are independent hinges."""
    if q.ndim != 2 or not np.all(np.isfinite(q)) or not len(q):
        raise ValueError("Expected a finite joint history")
    under, over = lo - q, q - hi
    excess = np.rad2deg(np.maximum(under, over))
    any_over = (excess > 0).any(1)
    entry = first(any_over)
    if entry == len(q):
        return entry, None, "", 0.0, 0, 0.0
    j = int(excess[entry].argmax())
    side = "min" if under[entry, j] > over[entry, j] else "max"
    end = entry + first(~any_over[entry:])
    return (
        entry,
        j,
        side,
        float(excess[entry, j]),
        end - entry,
        float(excess[entry:end].max()),
    )


def diagnose(m, values, q):
    ids = independent(m)
    if not np.all(m.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("Independent slides need a separate unit")
    lo, hi = m.jnt_range[ids].T
    if q.shape != (len(values) * 5, len(ids)) or not torch.isfinite(values).all():
        raise ValueError("Invalid synchronized history")
    entry, j, side, initial, span, peak = excursion(q, lo, hi)
    strict = credit(values[:, None], 400)
    # A shadow calculation using identical observations and physics. Ignore
    # ONLY the joint flag; any other failure is still a hard boundary.
    shadow = values.clone()
    shadow[:, 8] = shadow[:, 8].clamp_min(0)
    other = credit(shadow[:, None], 400)
    end = int(other["valid"].item())
    stop = int(strict["valid"].item())
    crossed = entry < 5 * end
    joint = m.joint(int(ids[j])).name if j is not None else ""
    recovered = entry + span < 5 * end
    all_excess = float((-values[:end, 8]).clamp_min(0).max()) if end else 0.0
    if min(entry // 5, end) != stop:
        raise ValueError("Joint history and training mask disagree")
    leg = ["hip_flexion", "knee_angle", "ankle_angle"]
    joint_peaks = {}
    for name in leg:
        ix = [int(np.flatnonzero(ids == m.joint(name + "_" + s).id)[0]) for s in "rl"]
        joint_peaks[name + "_max_deg"] = (
            float(np.rad2deg(q[: 5 * end, ix].max())) if end else ""
        )
    kind = ""
    if end < len(values):
        r = values[end]
        kind = next(
            k
            for k, bad in (
                ("head", r[9] < 0.7),
                ("foot_support", r[10] <= 0),
                ("body_contact", r[11] >= 1),
                ("slip", r[3] >= 30),
                ("com", r[:2].abs().max() >= 30),
            )
            if bad
        )
    return dict(
        strict=int(strict["hit"]),
        valid_ticks=stop,
        other_ticks=end,
        first_other=kind,
        joint_first=int(crossed),
        simultaneous=int(entry // 5 == end < len(values)),
        joint=joint if crossed else "",
        side=side if crossed else "",
        first_ms=2 * (entry + 1) if crossed else "",
        entry_deg=initial if crossed else "",
        episode_peak_deg=peak if crossed else "",
        episode_ms=2 * span if crossed else "",
        reentered=int(crossed and recovered),
        max_before_other_deg=all_excess,
        strict_depth_mm=float(strict["depth"]),
        other_depth_mm=float(other["depth"]),
        shadow_hit=int(other["hit"]),
        shadow_return=int(other["returned"]),
        masked_decisions=int(
            np.sum(
                (np.arange(0, len(values), 4) > stop)
                & (np.arange(0, len(values), 4) <= end)
            )
        ),
        **joint_peaks,
    )


@torch.no_grad()
def measure(policy, meta, world, x, condition):
    z = world.start(x)
    context = (
        policy.context(condition, z)
        if hasattr(policy, "motor")
        else policy.encode(condition)
    )
    memory = None
    values, path = [], []
    for i in range(meta["period"]):
        if i % meta["block"] == 0:
            u, memory = policy(z, context, memory)
        z, obs = world.step(u.to(world.dtype))
        values.append(obs)
        path.append(world.joint_trace.clone())
    v = torch.stack(values).cpu()
    q = (
        torch.stack(path)
        .transpose(1, 2)
        .reshape(len(path) * 5, len(x), -1)
        .cpu()
        .numpy()
    )
    return [diagnose(world.m, v[:, j], q[:, j]) for j in range(len(x))]


@torch.no_grad()
def onset_test(m, policy, meta, x, condition, threads, ticks=40):
    """Counterfactual starts only. Neither fixed trace is a training policy.

    Compare the stationary recruitment, the first neural output held fixed,
    and normal closed-loop commands. The second and third arms must be
    identical to numerical precision throughout the first decision.
    """
    if hasattr(policy, "motor") or ticks < meta["block"]:
        raise ValueError("Use the original student and a complete first command")
    n = len(x)
    ids = independent(m)
    lo, hi = torch.from_numpy(m.jnt_range[ids].T)
    idx = m.jnt_qposadr[ids]
    knees = [int(np.flatnonzero(ids == m.joint("knee_angle_" + s).id)[0]) for s in "rl"]
    margin = torch.minimum(x[:, idx] - lo, hi - x[:, idx]).amin(1)
    world = NativeWorld(m, 3 * n, threads, trace_limits=True)
    fixed = x[:, -m.na :]
    hidden = None
    code = policy.encode(condition)
    history, support = [], []
    try:
        z = world.start(x.repeat(3, 1))
        for i in range(ticks):
            if not i % meta["block"]:
                u, hidden = policy(z[2 * n :], code, hidden)
                if i == 0:
                    first_u = u.clone().double()
            z, obs = world.step(torch.cat([fixed, first_u, u.double()]))
            history.append(world.joint_trace[:, :, knees].clone())
            support.append(obs[:, 10])
    finally:
        world.close()
    a = torch.cat(history, dim=1).reshape(3, n, -1, 2)
    if not torch.equal(a[1, :, : 5 * meta["block"]], a[2, :, : 5 * meta["block"]]):
        raise ValueError("First command control mismatch")
    threshold = lo[knees]
    a = torch.rad2deg(a - threshold)
    fz = torch.stack(support, dim=1).reshape(3, n, -1)
    out = []
    for j in range(n):
        row = {
            "initial_min_deg": float(torch.rad2deg(margin[j])),
            "initial_knee_min_deg": float(
                torch.rad2deg(x[j, idx[knees]] - threshold).min()
            ),
            "rms_change": float((first_u[j] - fixed[j]).square().mean().sqrt()),
            "saturated": int((first_u[j] >= 1.0).sum()),
            "first_40ms_difference_deg": float(
                (a[1, j, :20] - a[0, j, :20]).abs().max()
            ),
        }
        for k, mode in enumerate(("initial", "first", "feedback")):
            trace = a[k, j].amin(-1)
            t = first(trace.numpy() < 0)
            row[mode + "_extension_ms"] = 2 * (t + 1) if t < len(trace) else ""
            row[mode + "_minimum_deg"] = float(trace.min())
            row[mode + "_support_N"] = float(fz[k, j].min())
        out.append(row)
    return out


def audit(
    weights, web, output, count, cache=None, threads=5, index=0, workers=1, onset=False
):
    torch.set_num_threads(1)
    policy, meta = load_policy(weights)
    if meta["block"] != 4 or meta["period"] != 461 or meta["goal"] != 400:
        raise ValueError("Expected one 400 mm squat")
    if not 0 <= index < workers:
        raise ValueError("Invalid split")
    policy.eval().requires_grad_(False)
    cases = training(meta["conditions"], count)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", buffering=1) as f:
        writer = None
        for i, (s, widths) in enumerate(cases):
            if i % workers != index:
                continue
            m = build(s)
            x, c = load_starts(m, web, widths, s, "cpu", torch.float64, cache)
            if onset:
                rows = onset_test(m, policy, meta, x, c, threads)
            else:
                world = NativeWorld(m, len(x), threads, trace_limits=True)
                try:
                    rows = measure(policy, meta, world, x, c)
                finally:
                    world.close()
            for w, row in zip(widths, rows, strict=True):
                row = dict(case=key(w, s), **row)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
            if onset:
                print(
                    i,
                    "first 400ms",
                    [
                        sum(bool(r[k + "_extension_ms"]) for r in rows)
                        for k in ("initial", "first", "feedback")
                    ],
                    flush=True,
                )
            else:
                print(
                    i,
                    "strict",
                    sum(r["strict"] for r in rows),
                    "joint first",
                    sum(r["joint_first"] for r in rows),
                    "shadow",
                    sum(r["shadow_hit"] for r in rows),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "web", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--cache", type=Path)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--onset", action="store_true")
    audit(**vars(p.parse_args()))
