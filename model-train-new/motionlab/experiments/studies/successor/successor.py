"""Learn state-dependent recovery from physical branches after full squat cycles."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import independent, mj, model, retarget
from motionlab.data.optimization import solve_soft_qp
from motionlab.experiments.studies._shared.conditional import audit, code
from motionlab.experiments.studies._shared.continuation import (
    Candidate,
    basis_probes,
    build,
    training_path,
)
from motionlab.experiments.studies._shared.demonstration import judge, rollout
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.skill_model import DepthLayer, SkillPolicy
from motionlab.experiments.studies.successor.segment_balance import ReachObjective


def single_actor(net, g):
    def act(x, f, _):
        a = net.act(torch.from_numpy(np.r_[x[0], f[0]]).float(), code(g))
        return a.clamp(0, 1).numpy()[None, :]

    return act


def collect(m, x, net, g, reps=1, branch=None, steps=None):
    if steps is None:
        steps = reps * PERIOD
    return rollout(
        m,
        x,
        single_actor(net, g),
        np.zeros((steps, 1, m.nu)),
        1,
        branch=branch,
        save_end=True,
    )


def fit_filters(guard, novel, units, reg, windows=1):
    # Find directions that distinguish actual deviations from previously
    # accepted states. Never input elapsed time to the actor.
    origin = guard[0]
    scale = np.maximum(
        np.std(guard, 0),
        np.r_[np.full(89, 0.004), np.full(88, 0.04), np.full(354, 0.018)],
    )
    a = (guard - origin) / scale
    x = (novel - origin) / scale
    b = np.r_[a, x]
    if windows < 1 or not len(x) or len(x) % windows:
        raise ValueError("Use complete, equally sampled windows")
    count = len(x) // windows
    y = np.tile(np.arange(count), windows)[:, None] / count * units - (
        np.arange(units) + 0.5
    )
    modes = 2 * np.exp(-0.5 * (y / 0.65) ** 2) - 0.3
    target = np.r_[np.zeros((len(a), units)) - 0.25, modes]
    center = b.mean(0)
    u, s, v = np.linalg.svd(b - center, full_matrices=False)
    proj = v.T @ ((s / (s * s + reg))[:, None] * (u.T @ (target - target.mean(0))))
    thresh = (a @ proj).max(0)
    mag = np.maximum((x @ proj - thresh).max(0), 0.2)
    return origin, proj / scale[:, None] / mag, -thresh / mag - 0.01


def features(guard, visited, g, sy, units, reg, windows=1):
    vals = fit_filters(guard, visited, units, reg, windows)
    x, mat, offset = [torch.tensor(v, dtype=torch.float32) for v in vals]
    layer = DepthLayer(x, mat, sy, 120, g, localized=True)
    layer.shift.copy_(offset)
    if layer.features(torch.from_numpy(guard).float()).any():
        raise RuntimeError("New neurons must be silent on the shared prefix")
    return layer


def checked_prefix(m, x, p, g, periods):
    prefix = collect(m, x, p, g, periods)
    # A failed partial movement is useful for learning but may not become a
    # protected repetition. The scalar evaluator checks every physics substep.
    q = prefix["states"][:, 0, m.jnt_qposadr[independent(m)]]
    bounds = m.jnt_range[independent(m)]
    peaks = prefix["metrics"][:, 0, 2].reshape(periods, PERIOD).max(1)
    if (
        not judge(prefix, g).all()
        or (peaks > g + 5).any()
        or (q < bounds[:, 0]).any()
        or (q > bounds[:, 1]).any()
    ):
        raise ValueError("The proposed training prefix contains a failed squat")
    return prefix


def initialize(
    m, x, p, g, other, units, reg, periods=1, protect=(), span=None, pool=False
):
    prefix = checked_prefix(m, x, p, g, periods)
    records = [prefix["states"][:-1, 0]]
    steps = len(records[0])
    for a in other:
        if a != g:
            keep = 1 + protect.count(a)
            records.append(collect(m, x, p, a, keep)["states"][:-1, 0])
            steps += PERIOD * keep
    n = 115
    visited = collect(m, x, p, g, branch=prefix["end"], steps=n)["states"][:-1, 0]
    steps += n
    windows = 1
    if span:
        # Charge every arm the same preparation cost and protect all physical
        # branch points even if only the centre changes the learned features.
        prefix["nearby"] = {}
        for b in (g - span, g + span):
            anchor = checked_prefix(m, x, p, b, periods)
            records.append(anchor["states"][:-1, 0])
            trial = collect(m, x, p, b, branch=anchor["end"], steps=n)["states"][:-1, 0]
            steps += periods * PERIOD + n
            prefix["nearby"][b] = anchor
            if pool:
                windows += 1
                visited = np.vstack((visited, trial))
    guard = np.vstack(records)
    sy = p.extra[0].sy
    layer = features(guard, visited, g, sy, units, reg, windows)
    a = layer.features(torch.from_numpy(visited).float()).numpy()
    print(
        g,
        "max",
        np.max(a, 0).round(2),
        "peak",
        np.argmax(a, 0),
        "active",
        (a > 0.10).sum(0),
        "norm",
        np.linalg.norm(layer.embed.numpy(), axis=0).round(1),
        flush=True,
    )
    return Candidate(p, layer, g), prefix, steps


def training_goal(goal, span, vary, index, steps):
    if not vary or index >= steps - 3:
        return goal
    return goal + (0, -1, 1)[index % 3] * span


def coordination(m, folder, goal, depth):
    """Fit a soft hip-knee coordination cue over relative depth from Web IK.

    No joint angle is ever assigned to the body used in forward dynamics.
    The signal compares changes in two movements, not absolute postures.
    """
    q = np.asarray(retarget(m, folder, goal)["qpos"])
    scratch = mj.MjData(m)
    height = []
    for state in q:
        scratch.qpos[:] = state
        mj.mj_forward(m, scratch)
        height.append(scratch.subtree_com[1, 2])
    z = (height[0] - np.asarray(height)) * 1000
    extent = z.argmax() + 1
    axes = [
        m.joint(f"{name}_{side}").qposadr[0]
        for side in "rl"
        for name in ("hip_flexion", "knee_angle")
    ]
    qd = np.rad2deg(q[:extent, axes] - q[:1, axes])
    knots, idx = np.unique(z[:extent], return_index=True)
    progress = depth.clip(0, goal) / goal
    target = qd[:, ::2] - qd[:, 1::2]
    curve = np.column_stack(
        [np.interp(progress * knots[-1], knots, v[idx]) for v in target.T]
    )
    return progress, curve


def reserve(horizontal, radius=20.0):
    """Keep the shape of a known balance path without rewarding near-failures."""
    return horizontal * (radius / max(float(abs(horizontal).max()), radius))


def stop_risk(angle, velocity, lo, hi, lookahead=0.05):
    """A training-only warning, in degrees. Never project angles or velocities.

    At a given clearance, motion towards the stop should cost more than
    motion away from it. Measure both limits on the same independent axis.
    """
    predicted = angle + velocity * lookahead
    return np.degrees(np.maximum(lo - predicted, predicted - hi))


def progression_risk(stand, current, lo, hi, ratio):
    """Estimate which excursions would run out of room on the next task.

    The linear extrapolation is a training heuristic for a preparatory
    movement. Never use this to decide if a deeper movement is possible.
    """
    projected = stand + (current - stand) * ratio
    return np.degrees(np.maximum(lo - projected, projected - hi))


def responsive_directions(activity, sent, basis):
    """Allocate probes to responsive muscles on each learned state feature.

    Every channel remains available. One unmasked pseudo-observation keeps
    rare and saturated directions in the search. The physical actuator still
    receives exactly the clipped network output at every step.
    """
    if (
        activity.ndim != 2
        or sent.ndim != 2
        or basis.ndim != 2
        or len(activity) != len(sent)
        or sent.shape[1] != len(basis)
    ):
        raise ValueError("One execution trace and a shared muscle basis required")
    weight = activity.T.astype(np.float64) ** 2
    active = ((sent > 0) & (sent < 1)).astype(float)
    response = (1 + weight @ active) / (1 + weight.sum(1, keepdims=True))
    q, r = np.linalg.qr(response[:, :, None] * basis[None])
    # Preserve the sign convention of the original directions.
    return q * np.where(np.diagonal(r, axis1=1, axis2=2)[:, None, :] < 0, -1.0, 1.0)


def focus_layer(ref, g, layer):
    """Fit local state features on the actor's own descent, braking and rise.

    Use the earlier cycle only for fitting. The new features cannot fire on
    the shallow part of that cycle and never read time or measured depth.
    """
    states = ref["states"][:-1, 0]
    z = np.r_[0.0, ref["metrics"][:-1, 0, 2]]
    active = z >= 0.35 * z.max()
    if active.sum() < len(layer.w) or (~active).sum() < 2:
        raise ValueError("Not enough independent standing and movement states")
    selected = features(states[~active], states[active], g, layer.sy, len(layer.w), 5.0)
    selected.low = layer.low
    return selected


def extension(
    m,
    x,
    p,
    start,
    goal,
    units,
    web_coord=None,
    toes=False,
    center=False,
    focus=False,
    responsive=False,
):
    """Shape a depth reward from the actor's own previous successful cycle."""
    net = build(m, x, p, start, goal, width=units - 1, features="local", toes=toes)
    ref = collect(m, x, p, start)
    if start == goal:
        # A near miss can supply a smooth search origin. Do not use a
        # collapsed/fallen trajectory or turn a failed command into a label.
        h = ref["metrics"][:, 0]
        l = ref["loads"][:, 0]
        if (
            l[:, :, :2].min() <= 0
            or l[:, :, 2].max() >= 1
            or h[:, 3].max() >= 30
            or abs(h[:, :2]).max() >= 30
            or abs(h[-50:, 2]).max() > 10
            or not 0.9 <= h[:, 2].max() / goal <= 1.1
        ):
            raise ValueError("Refine only a balanced full return, never a fall")
    if focus:
        net.layer = focus_layer(ref, goal, net.layer)
    if responsive:
        obs = torch.from_numpy(ref["states"][:-1, 0]).float()
        net.layer.sy = torch.as_tensor(
            responsive_directions(
                net.layer.features(obs).numpy(),
                ref["action"][:, 0],
                net.layer.sy.numpy(),
            ),
            dtype=net.layer.sy.dtype,
        )
    # These arrays are used in the loss only. Every trial starts at standing.
    ref["retained"] = bool(
        judge(ref, start).all() and ref["metrics"][:, 0, 2].max() <= start + 5
    )
    ref["end"] = None
    z = ref["metrics"][:, :, 2]
    z *= (goal + 2.5) / z.max()
    if center:
        ref["metrics"][:, :, :2] = reserve(ref["metrics"][:, :, :2])
    if web_coord:
        ref["coordination"] = coordination(m, web_coord, goal, z[:, 0])
    return net, ref, 2 * PERIOD


def probe_design(rng, shape, isolated, paired):
    """Equal rollout budget. A paired probe visits both sides of a direction.

    A fresh orthogonal subspace is drawn per update. When probing one learned
    feature at a time, take half the directions *within each* feature.
    """
    basis = basis_probes(rng, shape, isolated)
    n = len(basis)
    if not paired:
        return basis, np.vstack((np.zeros(n), np.eye(n)))
    if n % 2 or (isolated and shape[1] % 2):
        raise ValueError("Paired trials need an even number of directions")
    basis = basis[::2]
    eye = np.eye(n // 2)
    return basis, np.vstack((np.zeros(n // 2), eye, -eye))


def slope(y, scale, paired):
    # Same anchor for both estimators. The even part of the response cancels.
    if not paired:
        return (y[:, 1:] - y[:, :1]) / scale
    plus, minus = np.split(y[:, 1:], 2, axis=1)
    return (plus - minus) / (2 * scale)


def step(
    m,
    x,
    net,
    prefix,
    g,
    theta,
    H,
    rng,
    threads,
    scale=0.002,
    rad=0.06,
    isolated=False,
    omit=None,
    anticipate=False,
    paired=False,
):
    n = theta.size
    R, probes = probe_design(rng, theta.shape, isolated, paired)
    ti = np.r_[np.arange(4, H - 1, 5), H - 1]
    ids = independent(m)
    addr = m.jnt_qposadr[ids]
    lo, hi = m.jnt_range[ids].T

    def batch(d):
        w = (theta.ravel() + d @ R).reshape(-1, *theta.shape)
        u = torch.tensor(w, dtype=torch.float32)

        def act(states, contact, _):
            ob = torch.tensor(np.column_stack((states, contact)), dtype=torch.float32)
            return net.for_goal(ob, g, u).clamp(0, 1).numpy()

        r = rollout(
            m,
            x,
            act,
            np.zeros((H, len(w), m.nu)),
            threads,
            branch=prefix["end"],
            training_prefix=True,
        )

        def flat(a):
            return np.moveaxis(a, 1, -1).reshape(-1, len(w))

        def rel(key):
            return r[key] - prefix[key][: len(r[key]), :1]

        h = r["metrics"]
        l = r["loads"]
        j = r["joints"]
        q = r["states"][:, :, addr]
        a = np.rad2deg(rel("states")[:, :, addr])
        ab = rel("metrics")
        # Match movement outcomes, never muscle labels. Left/right and
        # speed deviations from the policy's own first repetition are explicit.
        eq = [
            flat(ab[ti, :, :3] / np.array([4.0, 3.0, 5.0])),
            flat(np.diff(ab[:, :, :3], axis=0)[ti - 1] / 0.8),
            flat(rel("joints")[ti] / np.array([4, 4, 2] * 2)),
            flat(a[ti + 1] / 11),
            flat(rel("loads")[ti, :, :, :2].mean(2) / 180),
        ]
        if prefix["end"] is None:
            # Give the body room to find a different posture at greater depth.
            eq[0] = flat(ab[ti, :, :3] / np.array([5.0, 4.0, 3.5]))
            eq[2] *= 0.25
            eq[3] *= 0.4
            if "coordination" in prefix:
                weight, target = prefix["coordination"]
                delta = j[ti] - prefix["joints"][:1]
                diff = delta[:, :, ::3] - delta[:, :, 1::3] - target[ti, None, :]
                eq.append(flat(diff * weight[ti, None, None] / 4.0))
            if "reach" in prefix:
                eq.append(flat(prefix["reach"].residual(r["states"], ti)))
        for i, key in enumerate(("position", "velocity", "joints", "posture", "loads")):
            if omit in (key, "tracking"):
                eq[i].fill(0.0)
        ex = np.rad2deg(np.maximum(lo - q.min(0), q.max(0) - hi))
        iq = [
            flat((abs(h[ti, :, :2]) - 24) / 3),
            (h[ti, :, 3] - 21) / 3,
            (ex.T + 0.3) / 0.15,
        ]
        if anticipate:
            qdot = r["states"][ti + 1, :, m.nq :][:, :, m.jnt_dofadr[ids]]
            risk = stop_risk(q[ti + 1], qdot, lo, hi)
            iq.append(flat((risk + 0.5) / 0.35))
        if "prepare_for" in prefix:
            risk = progression_risk(q[:1], q[ti + 1], lo, hi, prefix["prepare_for"] / g)
            iq.append(flat(risk / 0.35))
        if H > 211:
            tj = np.arange(211, H)
            eq += [
                h[tj, :, 2] / 4,
                np.diff(h[:, :, 2], axis=0)[tj - 1] / 0.35,
                flat((j[tj, :, 1::3] - prefix["joints"][:1, :, 1::3]) / 4),
            ]
            iq += [
                flat((abs(j[tj, :, 1::3] - prefix["joints"][:1, :, 1::3]) - 2.6) / 1.2)
            ]
        depth = training_path(r)[0][0]
        if H >= 130:
            eq += [(depth[None] - g - 2.5) / 1.1]
        e, v = np.vstack(eq), np.vstack(iq)
        z = np.vstack(
            [flat(r["action"][ti] / 0.7), flat(a[ti + 1] / 32), flat(h[ti, :, :3] / 60)]
        )
        bad = (
            (l[:, :, :, :2].min((2, 3)) <= 0)
            | (l[:, :, :, 2].max(2) >= 1)
            | (np.max(abs(h[:, :, :2]), 2) >= 30)
            | (h[:, :, 3] >= 30)
        )
        ok = ~np.maximum.accumulate(bad, axis=0)
        cost = np.linalg.norm(np.vstack([e, v.clip(min=0)]), axis=0)
        cost += 2.0 * bad.sum(0)
        s = {
            "log_peak": depth,
            "valid": ok.sum(0),
            "depth": np.where(ok, h[:, :, 2], 0).max(0),
            "drift": abs(h[:, :, :2]).max((0, 2)),
            "slip": h[:, :, 3].max(0),
            "margin": -ex.max(1),
            "zerr": abs(ab[:, :, 2]).max(0),
            "tail": h[-1, :, 2],
            "knee": abs(j[-1, :, 1::3] - prefix["joints"][0, :, 1::3]).max(1),
        }
        return w, s, e, v, z, cost

    _, _, e, v, z, _ = batch(probes * scale)
    J, D, T = [slope(y, scale, paired) for y in (e, v, z)]
    reg = T.T @ T + np.eye(len(R)) * (1 + 1 / rad**2)
    cur = J.T @ J + reg
    bias = R @ theta.ravel()
    d = solve_soft_qp(cur, J.T @ e[:, 0] + bias, v[:, 0], D, rad)
    d *= min(1, rad * 2 / max(1e-9, np.linalg.norm(d)))
    frac = np.array([1.4, 1.0, 0.65, 0.38, 0.2, 0.1, 0.04, 0.0])
    prop = frac[:, None] * d
    w, s, ee, vv, _, cost = batch(prop)
    before = cost[-1]
    repair = []
    for i in (1, 3, 5):
        b = prop[i]
        cb = solve_soft_qp(
            cur + reg,
            J.T @ (ee[:, i] - J @ b) + bias - reg @ b,
            vv[:, i] - D @ b,
            D,
            rad,
        )
        for alpha in [1, 0.5, 0.2]:
            repair.append(
                b + alpha * (cb - b) if omit != "repair" else b * (1 - alpha * 0.33)
            )
    alt = batch(np.asarray(repair))
    i = cost.argmin()
    alpha = frac[i]
    if alt[-1].min() < cost[i]:
        w, s, ee, vv, _, cost = alt
        i = cost.argmin()
        alpha = 0.43
    row = {k: float(y[i]) for k, y in s.items()}
    row.update(
        cost=float(cost[i]),
        before=float(before),
        alpha=float(alpha),
        horizon=H,
        trials=n + 18,
    )
    return w[i], row


@torch.no_grad()
def train(
    web,
    weight,
    out,
    goal,
    schedule,
    seed=7,
    units=5,
    threads=5,
    periods=1,
    isolated=False,
    probe=0.002,
    advance_from=None,
    omit=None,
    protect=(),
    band=None,
    web_coord=None,
    toes=False,
    center=False,
    anticipate=False,
    rebase=False,
    focus=False,
    responsive=False,
    span=None,
    pool=False,
    vary=False,
    reach=None,
    reach_web=None,
    prepare_for=None,
    paired=False,
):
    torch.set_num_threads(1)
    if (
        not schedule
        or any(h < 5 or h > PERIOD for h in schedule)
        or goal <= 120
        or threads < 1
        or units < 1
        or periods < 1
        or not 0 < probe < 1
        or ((pool or vary) and not span)
        or (bool(reach) != bool(reach_web))
        or (reach and advance_from is None)
        or (
            prepare_for is not None
            and (
                advance_from != goal
                or prepare_for <= goal
                or any(h != PERIOD for h in schedule)
            )
        )
        or (
            span is not None
            and (advance_from is not None or not band or not 0 < span < band)
        )
    ):
        raise ValueError("Invalid goal, prefix schedule or sampling options")
    if omit == "progress":
        # Keep the same multiset of horizons and exact physical cost.
        schedule = [
            *np.random.default_rng(seed + 1700).permutation(schedule[:-1]).tolist(),
            schedule[-1],
        ]
    m = model()
    with np.load(web, allow_pickle=False) as data:
        x = stand_state(m, data)
    p = SkillPolicy.load(weight)
    out.mkdir(parents=True, exist_ok=False)
    if advance_from is None:
        if web_coord is not None or toes or center or rebase or focus or responsive:
            raise ValueError("Use alternate progression options only when advancing")
        net, prefix, steps = initialize(
            m,
            x,
            p,
            goal,
            [120, 140, 160, 180, 200],
            units,
            5.0,
            periods,
            protect,
            span,
            pool,
        )
        if band is not None:
            if not 0 < band <= goal - 120:
                raise ValueError(
                    "Repeat feedback must preserve the original 120 mm command"
                )
            net.layer.low, net.layer.release = goal - band, goal + band
    else:
        if (
            not 160 <= advance_from <= goal
            or periods != 1
            or units < 2
            or band is not None
        ):
            raise ValueError("Use a lower command or refine one standing return")
        net, prefix, steps = extension(
            m,
            x,
            p,
            advance_from,
            goal,
            units,
            web_coord,
            toes,
            center,
            focus,
            responsive,
        )
        net.layer.rebase = rebase
        if prepare_for is not None:
            if not prefix["retained"]:
                raise ValueError("Start preparation at an already achieved goal")
            prefix["prepare_for"] = prepare_for
        if reach:
            prefix["reach"] = ReachObjective(
                m, x, reach_web, goal, prefix["metrics"][:, 0, 2], reach
            )
    t = time.monotonic()
    (out / "config.json").write_text(
        json.dumps(
            {
                "goal": goal,
                "units": units,
                "seed": seed,
                "probe": probe,
                "periods": periods,
                "protect": list(protect),
                "band": band,
                "toes": toes,
                "web_coord": bool(web_coord),
                "anticipate": anticipate,
                "rebase": rebase,
                "focus": focus,
                "responsive": responsive,
                "span": span,
                "pool": pool,
                "vary": vary,
                "center": center,
                "prepare_for": prepare_for,
                "reach": reach,
                "reach_web": (
                    {
                        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in (reach_web / "web-40.npz", reach_web / "web-320.npz")
                    }
                    if reach_web
                    else None
                ),
                "schedule": schedule,
                "isolated": isolated,
                "paired": paired,
                "advance_from": advance_from,
                "omit": omit,
                "mujoco": mj.__version__,
                "web_sha256": hashlib.sha256(web.read_bytes()).hexdigest(),
                "initial_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
            }
        )
    )
    theta = net.layer.w.numpy().astype(float)
    rng = np.random.default_rng(seed)
    rad = 0.06
    stall = 0
    with (out / "log.jsonl").open("w") as log:
        for i, H in enumerate(schedule):
            current = training_goal(goal, span, vary, i, len(schedule))
            theta, row = step(
                m,
                x,
                net,
                prefix if current == goal else prefix["nearby"][current],
                current,
                theta,
                H,
                rng,
                threads,
                probe * [1.0, 0.3, 3.0, 0.1][stall % 4],
                rad,
                isolated,
                omit,
                anticipate,
                paired,
            )
            n = net.apply(theta)
            torch.save(n.checkpoint(), out / "policy.pt")
            steps += row["trials"] * H
            row.update(
                iteration=i + 1,
                steps=steps,
                seconds=time.monotonic() - t,
                training_goal=current,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                H,
                *[
                    k + f"={row[k]:.2f}"
                    for k in (
                        "seconds",
                        "depth",
                        "valid",
                        "zerr",
                        "drift",
                        "slip",
                        "tail",
                        "margin",
                        "before",
                        "cost",
                        "alpha",
                    )
                ],
                flush=True,
            )
            stall = stall + 1 if row["alpha"] < 0.07 else 0
            rad = np.clip(
                rad
                * (
                    1.20
                    if row["alpha"] > 0.5
                    else (1.0 if row["alpha"] > 0.2 else 0.63)
                ),
                0.006,
                0.12,
            )
    n = SkillPolicy.load(out / "policy.pt")
    row = audit(m, x, n, goal, 3, out=out / f"{goal}.npz")
    (out / "results.json").write_text(json.dumps(row, indent=2))
    print(row, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ["web", "weight", "out"]:
        a.add_argument(k, type=Path)
    a.add_argument("goal", type=int)
    a.add_argument("schedule", nargs="+", type=int)
    for k, v in [("seed", 7), ("threads", 5), ("units", 5), ("periods", 1)]:
        a.add_argument("--" + k, type=int, default=v)
    a.add_argument("--isolated", action="store_true")
    a.add_argument(
        "--paired",
        action="store_true",
        help="Probe both signs in a fresh half-dimensional subspace for equal cost",
    )
    a.add_argument("--probe", type=float, default=0.002)
    a.add_argument("--advance-from", type=int)
    a.add_argument(
        "--prepare-for",
        type=int,
        help="Compare available range at the next depth while retaining the present task",
    )
    a.add_argument("--reach", choices=("arms", "torso", "both"))
    a.add_argument(
        "--reach-web", type=Path, help="Web folder for mass-weighted balance scores"
    )
    a.add_argument(
        "--span", type=int, help="Collect adjacent physical branches at this spacing"
    )
    a.add_argument(
        "--pool",
        action="store_true",
        help="Fit state features using all three visited windows",
    )
    a.add_argument(
        "--vary",
        action="store_true",
        help="Alternate neighbouring goals during optimization",
    )
    a.add_argument(
        "--responsive",
        action="store_true",
        help="Whiten feature-specific probes using measured excitation saturation",
    )
    a.add_argument(
        "--focus",
        action="store_true",
        help="Fit activation features on the active movement",
    )
    a.add_argument(
        "--rebase",
        action="store_true",
        help="Learn changes from the actual previous excitation in [0,1]",
    )
    a.add_argument(
        "--anticipate", action="store_true", help="Score near-term joint stop risk"
    )
    a.add_argument(
        "--center",
        action="store_true",
        help="Keep balance reserve in the training target",
    )
    a.add_argument(
        "--web-coord",
        type=Path,
        help="Web IK folder to score relative hip and knee motion",
    )
    a.add_argument(
        "--toes",
        action="store_true",
        help="Offer a bilateral forefoot excitation direction",
    )
    a.add_argument(
        "--band",
        type=int,
        help="Linear interpolation to zero at adjacent command knots",
    )
    a.add_argument(
        "--protect",
        type=int,
        nargs="+",
        default=(),
        help="Additional successful cycles to preserve per other command, e.g. 140 140",
    )
    a.add_argument(
        "--omit",
        choices=[
            "position",
            "velocity",
            "joints",
            "posture",
            "loads",
            "tracking",
            "progress",
            "repair",
        ],
    )
    train(**vars(a.parse_args()))
