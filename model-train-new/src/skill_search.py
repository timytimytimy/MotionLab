"""Model-based policy search. Fit a local map from neural weights to squat outcomes.

Every probe, and every attempted step in the line search, is an unassisted
MuJoCo rollout from the same standing state. Never write a pose into a rollout.
"""

import argparse
import json
import time
from pathlib import Path

import clarabel as cl
import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import least_squares

from conditional import audit, code, load_actor
from demonstrations import stand_state
from environment import PERIOD
from imitate import test
from native_batch import _library
from physics import independent, model
from skill_policy import SkillPolicy, explore, features, summary


def measures(r, s, m):
    """Columns are independent rollouts, rows are outcomes in mm, degrees or mm/s."""
    h = r["metrics"]
    j = r["joints"]
    x = h[:, :, 2]
    n = h.shape[1]

    def flat(x):
        return np.moveaxis(x, 1, -1).reshape(-1, n)

    ends = np.linspace(PERIOD - 50, PERIOD - 1, 6).astype(int)
    ids = independent(m)
    q = np.rad2deg(r["states"][:, :, m.jnt_qposadr[ids]])
    lo, hi = np.rad2deg(m.jnt_range[ids].T)
    over = np.maximum(lo - q.min(0), q.max(0) - hi)
    return (
        s["depth"][None],
        flat(h[9::10, :, :2]),
        flat(h[9::10, :, 3]),
        flat(j[2::3, :, 2::3]),
        flat(np.diff(x, axis=0)[ends - 1]) * 100,
        flat(x[ends]),
        flat(j[ends, :, 1::3] - j[0, :, 1::3]),
        over.T,
    )


def motion_trust(r, m, grid, scale):
    # Penalize a large predicted change from the current rollout, not the
    # distance to any desired pose, trajectory or teacher action.
    ti = np.arange(4, PERIOD, 5)
    idx = m.jnt_qposadr[independent(m)]
    q = np.rad2deg(r["states"][ti][:, :, idx])
    xyz = r["metrics"][ti, :, :3]
    u = r["action"][ti]
    arr = np.concatenate((q / 28, xyz / 100, u / 0.5), axis=2)
    p = np.moveaxis(arr, 1, -1).reshape(-1, q.shape[1])
    j = (p[:, 1:] - p[:, 0:1]) @ grid / scale
    return j.T @ j


def solve_soft_qp(h, linear, violation, grad, radius, *, walls=None):
    """Minimize a quadratic with squared penalties on positive violations."""
    n = len(linear)
    keep = (violation + np.linalg.norm(grad, axis=1) * radius * 2.5) > 0
    grad, violation = grad[keep], violation[keep]
    count = len(violation)
    if not count and walls is None:
        return np.linalg.solve(h, -linear)
    opts = cl.DefaultSettings()
    opts.verbose = False
    identity = sp.eye(count)
    subject = sp.hstack([sp.csc_matrix(grad), -identity], format="csc")
    if walls is not None:
        # Inequalities in the local parameter model only. A trial still runs
        # through the unchanged forward simulator and the original validator.
        intercept, jac = walls
        live = (intercept + np.linalg.norm(jac, axis=1) * radius * 2.5) > 0
        bound = sp.hstack(
            [sp.csc_matrix(jac[live]), sp.csc_matrix((int(live.sum()), count))]
        )
        subject = sp.vstack([subject, bound], format="csc")
        violation = np.r_[violation, intercept[live]]
        if not len(violation):
            return np.linalg.solve(h, -linear)
    problem = cl.DefaultSolver(
        sp.block_diag((sp.csc_matrix(h), identity), format="csc"),
        np.r_[linear, np.zeros(count)],
        subject,
        -violation,
        [cl.NonnegativeConeT(len(violation))],
        opts,
    )
    sol = problem.solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(str(sol.status))
    return np.array(sol.x[:n])


def early_cost(y, goal):
    z, b, f, a, v, t, k, l = y
    return np.concatenate(
        [
            (z - goal) / 2,
            b / 95,
            np.maximum(abs(b) - 15, 0) / 7,
            np.maximum(f - 16, 0) / 4,
            np.maximum(a - 29.65, 0) / 0.18,
            v / 60,
            t / 8,
            k / 7,
            np.maximum(abs(k) - 3.0, 0) / 1.5,
            np.maximum(l + 0.35, 0) / 0.10,
        ]
    )


def objective(y, goal, extended, skip):
    # Each squared hinge applies to an observed safety margin. The thresholds
    # for declaring success are checked separately by validation.score.
    drift, slip, unit = (22.0, 22.0, 6.0) if extended else (18.0, 19.0, 8.0)
    z, b, f, a, v, t, k, l = y
    eq = [
        (z - goal) / 1.6,
        b / (140 if extended else 100),
        t / (16 if extended else 8),
        v / 70,
        k / 8,
    ]
    iq = [
        (b - drift) / unit,
        (-b - drift) / unit,
        (f - slip) / 4,
        (a - 29.7) / 0.22,
        (k - 3) / 2,
        (-k - 3) / 2,
        (l + 0.25) / 0.14,
    ]
    if skip == "limit":
        iq[3] = iq[3] * 0
        iq[-1] = iq[-1] * 0
    if skip == "return":
        eq = eq[:2]
        iq = iq[:4] + iq[-1:]
    if skip == "balance":
        eq = eq[:1] + eq[2:]
        iq = iq[3:]
    return np.concatenate(eq), np.concatenate(iq)


def update(m, initial, net, goal, theta, rad, rng, threads, mode, skip=None):
    n = theta.size
    early = mode == "initial"
    extended = mode == "expand"
    grid = np.linalg.qr(rng.normal(size=(n, n)))[0]
    scale = (
        min(0.002, rad * 0.25)
        if early
        else min(0.00011 if extended else 0.0007, rad * 0.18)
    )
    if skip == "arms":
        grid.reshape(n, *theta.shape)[:, :, 8:10] = 0.0
    elif skip == "modes" and extended:
        grid.reshape(n, *theta.shape)[:, :, 10:] = 0.0

    def trial(delta):
        proposals = (theta.ravel()[None] + delta).reshape(-1, *theta.shape)
        goals = np.full(len(proposals), goal)
        batch = explore(
            m,
            initial,
            net,
            goals,
            torch.tensor(proposals, dtype=torch.float32),
            threads,
        )
        s = summary(batch, goals)
        return proposals, batch, s, measures(batch, s, m)

    _, r, _, ys = trial(np.vstack([np.zeros(n), grid * scale]))
    base = [i[:, 0] for i in ys]
    jac = [(i[:, 1:] - i[:, 0:1]) @ grid / scale for i in ys]
    if early:
        short = min(goal + 2, base[0].item() + 6)

        def fun(z):
            y = [a + j @ z for a, j in zip(base, jac, strict=True)]
            return np.r_[early_cost(y, short), z / rad, theta.ravel() + z]

        step = least_squares(fun, np.zeros(n), max_nfev=18, ftol=0.0003).x
        weights = np.array([1.25, 1, 0.7, 0.45, 0.25, 0.1, 0.04, 0])
    else:
        short = min(goal + 2.4, base[0].item() + (6 if extended else 5))
        eq, iq = objective(base, short, extended, skip)
        # Same affine residuals without their intercepts.
        j, d = objective(jac, 0, extended, skip)
        e0, i0 = objective([np.zeros_like(a) for a in base], 0, extended, skip)
        j -= e0[:, None]
        d -= i0[:, None]
        h = j.T @ j + (1 / rad**2 + 2.0) * np.eye(n)
        if extended and skip != "trust":
            h += motion_trust(r, m, grid, scale)
        step = solve_soft_qp(h, j.T @ eq + 2 * theta.ravel(), iq, d, rad)
        weights = np.array(
            [1.2, 1, 0.75, 0.5, 0.28, 0.14, 0.06, 0.03, 0.015, 0]
            if extended
            else [1.2, 1, 0.75, 0.5, 0.28, 0.14, 0.06, 0]
        )
    if skip == "arms":
        step.reshape(theta.shape)[:, 8:10] = 0
    if skip == "modes" and extended:
        step.reshape(theta.shape)[:, 10:] = 0
    step *= min(1.0, rad * 1.8 / max(1.0e-10, np.linalg.norm(step)))
    props, _, s, real = trial(weights[:, None] * step)
    if early:
        costs = np.asarray(
            [
                np.linalg.norm(early_cost([y[:, i] for y in real], short))
                for i in range(len(props))
            ]
        )
    else:
        eq, iq = objective(real, short, extended, skip)
        costs = np.linalg.norm(np.vstack((eq, np.maximum(iq, 0))), axis=0)
    costs += 5 * (~s["stood"]) + 5000 * (s["valid"] < PERIOD)
    i = costs.argmin()
    row = {k: float(v[i]) for k, v in s.items()}
    row.update(
        clearance=-float(real[-1][:, i].max()),
        alpha=float(weights[i]),
        short=short,
        trials=n + 1 + len(weights),
        before=base[0].item(),
        norm=float(np.linalg.norm(props[i])),
    )
    return props[i], row


def expand(ref, sy):
    """Add directions seen in this policy's own muscle commands, orthogonal to the mechanical basis."""
    u = ref["u"] - ref["u"][:1]
    mat = sy.numpy()
    _, _, v = np.linalg.svd(u - (u @ mat) @ mat.T, full_matrices=False)
    return torch.from_numpy(np.column_stack([mat, v[:6].T]).astype("f"))


@torch.no_grad()
def calibrate(m, x, net, threads):
    # A single learned scalar for the curvature of the shared response.
    samples = torch.linspace(-0.1, 0.9, 21)
    goals = np.full(len(samples), 140)
    theta = (code(140) + samples * 0.25)[:, None, None] * net.slope
    b = explore(m, x, net, goals, theta, threads)
    s = summary(b, goals)
    excess = measures(b, s, m)[-1].max(0)
    cost = (
        abs(s["depth"] - 142.5)
        + 1e3 * (1 - s["stood"])
        + np.maximum(excess + 0.08, 0) * 1e3
    )
    net.curvature.copy_(samples[cost.argmin()])
    return len(samples)


@torch.no_grad()
def train(web, weights, out, seed=7, threads=7, skip=None, expand_steps=3):
    _library()
    torch.set_num_threads(1)
    m = model()
    with np.load(web, allow_pickle=False) as w:
        initial = stand_state(m, w)
    actor = load_actor(weights)
    ref = test(m, initial, lambda x: actor.act(x, 0.0))
    out.mkdir(parents=True, exist_ok=False)
    origin, embed, sy = features(m, actor, initial, ref, 5, arms_included=True)
    goal = 160
    started = time.monotonic()
    count = 1
    net = None
    (out / "config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "threads": threads,
                "skip": skip,
                "expand_steps": expand_steps,
                "start": str(weights.name),
            },
            indent=2,
        )
    )
    with (out / "log.jsonl").open("w") as log:
        for mode, steps, rad in [
            ("initial", 6, 0.045),
            ("refine", 1, 0.07),
            ("expand", expand_steps, 0.07),
        ]:
            if mode == "expand":
                sy = expand(ref, sy)
            prior = net
            net = SkillPolicy(actor, origin, embed, sy, gated=skip != "gate")
            if prior is not None:
                net.slope[:, : prior.slope.shape[1]] = prior.slope
            rng = np.random.default_rng(seed)
            theta = net.slope.numpy().astype(float)
            for i in range(steps):
                theta, row = update(
                    m, initial, net, goal, theta, rad, rng, threads, mode, skip
                )
                net.slope.copy_(torch.as_tensor(theta))
                count += row["trials"]
                row.update(
                    mode=mode,
                    iteration=i + 1,
                    steps=count * PERIOD,
                    train_s=time.monotonic() - started,
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(
                    mode,
                    i + 1,
                    row["steps"],
                    round(row["depth"], 2),
                    round(row["clearance"], 3),
                    row["stood"],
                    round(row["train_s"], 2),
                    flush=True,
                )
                alpha = row["alpha"]
                rad = np.clip(
                    rad * (1.2 if alpha >= 0.7 else (0.7 if alpha >= 0.25 else 0.46)),
                    0.002,
                    0.09,
                )
            torch.save(net.checkpoint(), out / f"{mode}.pt")
    count += calibrate(m, initial, net, threads)
    torch.save(net.checkpoint(), out / "policy.pt")
    net = SkillPolicy.load(out / "policy.pt")
    rows = [
        audit(m, initial, net, g, 3, out=out / f"{g}.npz")
        for g in (120, 140, 160, 130, 150)
    ]
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    print(
        count * PERIOD,
        [
            (r["goal"], round(r["depth"], 2), r["consecutive"], r["joint_excess"])
            for r in rows
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--expand-steps", type=int, default=3)
    p.add_argument(
        "--skip",
        choices=["arms", "modes", "trust", "return", "balance", "limit", "gate"],
    )
    train(**vars(p.parse_args()))
