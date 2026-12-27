"""Continue a learned policy in depth, or improve its margins at the same depth.

The extra neurons see current proprioception only. Each
iteration makes a local prediction, then checks candidate weights in MuJoCo.
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from conditional import audit, code
from demonstrations import stand_state
from environment import PERIOD
from imitate import test
from native_batch import _library
from physics import arms, basis, gains, independent, mj, model, retarget, tangent
from skill_policy import DepthLayer, SkillPolicy, explore, summary
from skill_search import expand, measures, solve_soft_qp


class Candidate:
    """A batch of possible parameter updates of the latest feedback layer."""

    def __init__(self, prior, layer, start):
        self.prior = prior
        self.layer = layer
        self.start = start

    def decode(self, obs, c, w):
        return self.for_goal(obs, self.layer.high, w)

    def for_goal(self, obs, goal, w):
        cmd = torch.as_tensor(code(goal), dtype=obs.dtype, device=obs.device)
        local = self.layer.local(cmd)
        gate = local * self.layer.command_gain(local)
        return self.layer.combine(
            self.prior.act(obs, cmd), gate * self.layer.direction(obs, w)
        )

    @torch.no_grad()
    def apply(self, w):
        net = copy.deepcopy(self.prior)
        new = copy.deepcopy(self.layer)
        new.w.copy_(torch.as_tensor(w))
        net.extra.append(new)
        return net


def smooth_features(states, ids, scale, nqv, width):
    """Ridge-fit a few slow features to a policy's own observed motion.

    The Fourier functions shape a training projection only. Inference is a
    linear projection of the live state, with no time index or stored clip.
    A return through the same configuration can be distinguished by velocity
    and by lagged muscle activations. No muscle target enters this regression.
    """
    use = np.r_[ids, np.arange(nqv, states.shape[1])]
    dx = states[:, use] - states[0, use]
    units = np.r_[scale, np.maximum(0.12, dx[:, len(ids) :].std(axis=0))]
    a = dx / units
    phase = 2 * np.pi * np.linspace(0.0, 1.0, len(a))
    y = np.stack(
        [
            1 - np.cos((i // 2 + 1) * phase)
            if i % 2 == 0
            else np.sin((i // 2 + 1) * phase)
            for i in range(width)
        ],
        axis=1,
    )
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    gain = s / (s * s + 0.001 * s[0] ** 2 + 1.0e-8)
    w = vt.T @ (gain[:, None] * (u.T @ y))
    projected = a @ w
    w /= np.maximum(np.mean(projected**2, axis=0) ** 0.5, 0.15)
    embed = np.zeros((states.shape[1], width))
    embed[use] = w / units[:, None]
    return embed


def local_features(states, ids, scale, nqv, count):
    """Fit compact activity windows on a single unassisted movement.

    The only fitted objects are affine projections of proprioception. Neither
    states from the trajectory nor its sample index enter a deployed policy.
    """
    use = np.r_[ids, np.arange(nqv, states.shape[1])]
    units = np.r_[scale, np.maximum(0.12, states[:, nqv:].std(0))]
    a = (states[:, use] - states[0, use]) / units
    center = a.mean(0)
    u, s, vt = np.linalg.svd(a - center, full_matrices=False)
    t = np.linspace(0, 1, len(a))[:, None]
    distance = t * count - (np.arange(count) + 0.5)
    y = 2.0 * np.exp(-0.5 * (distance / 0.55) ** 2) - 0.72
    gain = s / (s * s + 0.00005 * s[0] ** 2 + 1.0e-8)
    w = vt.T @ (gain[:, None] * (u.T @ (y - y.mean(0))))
    shift = y.mean(0) - center @ w
    embed = np.zeros((states.shape[1], count))
    embed[use] = w / units[:, None]
    return embed, shift


def build(
    m,
    x,
    prior,
    start,
    goal,
    width=5,
    nsy=16,
    features="pca",
    self_modes=False,
    toes=False,
):
    # A bounded correction may taper past the highest trained command.
    # The taper is not an independently verified depth. Use the actual
    # next command when sampling candidates, as the deployed actor does.
    frontier = max([160.0, *(e.high for e in prior.extra)])
    if start != frontier:
        raise ValueError(
            "Start at the last trained command so training and inference agree"
        )
    ref = test(m, x, lambda o: prior.act(o, code(start)), 1)
    q = ref["states"][:-1]
    vaddr, qaddr = tangent(m)
    ids = np.r_[qaddr, vaddr + m.nq]
    a = q[:, ids] - q[0, ids]
    minscale = np.r_[
        np.full(3, 0.050),
        np.full(4, 0.13),
        np.full(len(qaddr) - 7, 0.12),
        np.full(len(vaddr), 0.35),
    ]
    scale = np.maximum(a.std(0), minscale)
    shift = None
    if features == "local":
        embed, shift = local_features(q, ids, scale, m.nq + m.nv, width + 1)
    elif features == "smooth":
        embed = smooth_features(q, ids, scale, m.nq + m.nv, width)
    else:
        _, s, v = np.linalg.svd(a / scale, full_matrices=False)
        embed = np.zeros((m.nq + m.nv, width))
        embed[ids] = (v[:width] / s[:width, None] * len(q) ** 0.5).T / scale[:, None]
    d = mj.MjData(m)
    mats = []
    for state in q[::10]:
        d.qpos[:] = state[: m.nq]
        mj.mj_forward(m, d)
        mats.append(arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None])
    mt = np.mean(mats, 0)
    sy = np.column_stack(
        [
            mt[:, 17:23] + mt[:, 24:30],
            mt[:, 0],
            mt[:, 3] + mt[:, 10],
            mt[:, 4] + mt[:, 11],
            mt[:, 5] + mt[:, 12],
            mt[:, 6] + mt[:, 13],
            mt[:, 17:22] - mt[:, 24:29],
            mt[:, 1:3],
            mt[:, 4] - mt[:, 11],
            mt[:, 6] - mt[:, 13],
        ]
    )
    if toes:
        if nsy != 16 or self_modes:
            raise ValueError("Compare equal-size mechanical bases")
        # Offer one shared forefoot direction in place of ankle asymmetry.
        # This is a learned direction of excitation, never an imposed moment.
        sy[:, 15] = mt[:, 23] + mt[:, 30]
    sy = np.linalg.qr(sy)[0][:, :nsy]
    if self_modes:
        if not 12 <= nsy <= 17:
            raise ValueError(
                "Use the 11 shared mechanical directions and 1–6 learned ones"
            )
        sy = expand(ref, torch.from_numpy(sy[:, :11])).numpy()[:, :nsy]
    previous = max([goal - 20, *(e.low for e in prior.extra if e.high == goal)])
    layer = DepthLayer(
        *[torch.tensor(p, dtype=torch.float32) for p in (x[: len(embed)], embed, sy)],
        start if goal > start else previous,
        goal,
        localized=shift is not None,
    )
    if shift is not None:
        layer.shift.copy_(torch.as_tensor(shift))
    return Candidate(prior, layer, start)


def observe(m, r, s):
    h = r["metrics"]
    n = h.shape[1]

    def flat(y):
        return np.moveaxis(y, 1, -1).reshape(-1, n)

    js = independent(m)
    q = np.rad2deg(r["states"][:, :, m.jnt_qposadr[js]])
    dv = flat((q[-1:] - q[-11:-10]) * 2)
    pos = flat(q[[-50, -25, -1]] - q[:1])
    sep = flat(q[8::9, :, 17:24] - q[8::9, :, 24:31])
    all_q = flat(q[2::5])
    z, b, f, a, v, t, k, l = measures(r, s, m)
    return (
        z,
        b,
        f,
        a,
        v,
        t,
        k,
        l,
        pos,
        dv,
        sep,
        flat(h[3::5, :, 2]),
        all_q,
        flat(r["action"][3::5]),
    )


def closure(m, r, ref, prior):
    # Only the held stand at the end of the actor's own easiest successful movement.
    b = prior.actor.body
    # This is a training metric only. Compare identical timestamps between
    # the two episodes, using a 10 ms lag for the completed load window.
    # Policy inputs themselves always use the most recent contact window.
    tim = np.array([PERIOD - 48, PERIOD - 23, PERIOD])
    feat = np.column_stack((ref["states"][tim], ref["loads"][tim - 2, :, :2].mean(1)))
    testobs = np.concatenate(
        (r["states"][tim], r["loads"][tim - 2, :, :, :2].mean(2)), axis=2
    )
    cur = b.embed(torch.tensor(testobs, dtype=torch.float32))
    stand = b.embed(torch.tensor(feat, dtype=torch.float32))
    norm = (cur - stand[:, None]) / b.scale
    return np.moveaxis(norm.numpy().astype(float), 1, -1).reshape(
        -1, r["states"].shape[1]
    )


class Reach:
    """A soft upper-body cue at the bottom, derived from Web geometry only."""

    def __init__(self, m, folder, goal):
        self.m = m
        # Scratch data for forward kinematics. Never passed to mj_step.
        self.d = mj.MjData(m)
        self.bodies = [m.body(x).id for x in ("sacrum", "head", "lunate_r", "lunate_l")]
        q = np.asarray(retarget(m, folder, min(goal, 320))["qpos"])
        self.target = self.measure(q[np.argmin(q[:, 2])])

    def measure(self, q):
        self.d.qpos[:] = q
        mj.mj_kinematics(self.m, self.d)
        pelvis, head, right, left = self.d.xpos[self.bodies]
        hands = (right + left) * 0.5
        return np.array(
            [head[0] - pelvis[0], hands[0] - pelvis[0], hands[2] - pelvis[2]]
        )

    def residual(self, r):
        z = r["metrics"][4::10, :, 2]
        q = r["states"][5::10, :, : self.m.nq]
        w = np.maximum(z - 0.72 * z.max(0), 0.0) ** 2
        w /= w.sum(0).clip(min=1e-6)
        avg = np.zeros((z.shape[1], 3))
        for i, j in zip(*np.nonzero(w), strict=True):
            avg[j] += w[i, j] * self.measure(q[i, j])
        return ((avg - self.target) / np.array([0.016, 0.042, 0.065])).T


def losses(y, goal, mode, cl=None, *, center=False):
    z, b, f, a, v, t, k, l, p, d, sep, _track, _motion, _act = y
    if cl is not None:
        if mode == "advance":
            eq = np.concatenate(
                (
                    (z - goal) / 1.25,
                    b / (14 if center else 145),
                    t / 16,
                    v / 70,
                    k / 12,
                    p / 60,
                    d / 50,
                    sep / 95,
                    cl / 42,
                )
            )
            iq = np.concatenate(
                (
                    (b - 24) / 5,
                    (-b - 24) / 5,
                    (f - 20) / 5,
                    (a - 29.35) / 0.46,
                    (k - 2.8) / 1.8,
                    (-k - 2.8) / 1.8,
                    (l + 0.35) / 0.16,
                )
            )
        else:
            eq = np.concatenate(
                (
                    (z - goal) / 0.55,
                    b / 85,
                    t / 10,
                    v / 75,
                    k / 7,
                    p / 32,
                    d / 33,
                    sep / 80,
                    cl / 13,
                )
            )
            iq = np.concatenate(
                (
                    (b - 16) / 7,
                    (-b - 16) / 7,
                    (f - 15) / 5,
                    (a - 28.25) / 1.45,
                    (k - 2) / 1.8,
                    (-k - 2) / 1.8,
                    (l + 1.5) / 0.48,
                )
            )
        return eq, iq
    if mode == "margin":
        eq = np.concatenate(
            ((z - goal) / 0.75, b / 55, t / 8, v / 60, k / 6, p / 20, d / 25, sep / 60)
        )
        iq = np.concatenate(
            (
                (b - 15) / 6,
                (-b - 15) / 6,
                (f - 14) / 5,
                (a - 27.65) / 1.35,
                (k - 2.0) / 2,
                (-k - 2.0) / 2,
                (l + 1.9) / 0.48,
            )
        )
        return eq, iq
    eq = np.concatenate(
        ((z - goal) / 1.3, b / 145, t / 16, v / 70, k / 9, p / 40, d / 42, sep / 78)
    )
    iq = np.concatenate(
        (
            (b - 23) / 6,
            (-b - 23) / 6,
            (f - 21) / 5,
            (a - 29.52) / 0.34,
            (k - 3) / 1.5,
            (-k - 3) / 1.5,
            (l + 0.25) / 0.13,
        )
    )
    return eq, iq


def budget_limits(r, clearance):
    """Distance to existing pass criteria at full control rate, in physical units."""
    h = r["metrics"]
    # Knee excursion here means error on return, not allowable flexion at depth.
    j = r["joints"][:, :, 1::3]
    x = h[:, :, :2]
    z = h[-50:, :, 2]
    k = j[-50:] - j[:1]

    def flat(a):
        return np.moveaxis(a, 1, -1).reshape(-1, h.shape[1])

    return np.vstack(
        [
            flat(x) - 30,
            flat(-x) - 30,
            h[:, :, 3] - 30,
            z - 10,
            -z - 10,
            flat(k) - 5,
            flat(-k) - 5,
            clearance,
        ]
    )


def training_path(r):
    """Keep derivatives continuous at a task miss, never beyond lost contact.

    Only the loss sees this depth. Summary, curriculum advancement and serial
    verification retain the original first-violation censoring.
    """
    f = r["loads"]
    bad = (f[:, :, :, :2].min((2, 3)) <= 0) | (f[:, :, :, 2].max(2) >= 1)
    z = np.where(np.maximum.accumulate(bad, axis=0), 0, r["metrics"][:, :, 2])
    return z.max(0, keepdims=True), bad.any(0)


def basis_probes(rng, shape, separate):
    """Vary one learned state feature at a time, or the full layer jointly."""
    h, n = shape
    if separate:
        pieces = np.linalg.qr(rng.normal(size=(h, n, n)))[0]
        return (pieces[:, :, None, :] * np.eye(h)[:, None, :, None]).reshape(
            h * n, h * n
        )
    return np.linalg.qr(rng.normal(size=(h * n, h * n)))[0]


def move(
    m,
    x,
    net,
    goal,
    theta,
    rad,
    rng,
    threads,
    mode,
    scale=0.00022,
    reference=None,
    repair=True,
    skip=None,
    probes_target=None,
    feasible=False,
    center=False,
    reach=None,
    separate=False,
    graded=False,
):
    anchor = reference is not None
    d = theta.size
    basis = basis_probes(rng, theta.shape, separate)

    def trial(delta):
        proposals = (theta.ravel() + delta).reshape(-1, *theta.shape)
        goals = np.full(len(proposals), goal)
        r = explore(
            m, x, net, goals, torch.tensor(proposals, dtype=torch.float32), threads
        )
        s = summary(r, goals)
        a = list(observe(m, r, s))
        if graded:
            a[0], s["support_lost"] = training_path(r)
            s["training_peak"] = a[0][0]
        cl = closure(m, r, reference, net.prior) if anchor else None
        if skip == "state":
            cl.fill(0)
        elif skip == "symmetry":
            a[10].fill(0)
        elif skip == "posture":
            a[8].fill(0)
            a[9].fill(0)
        if reach is not None:
            # Same scaling as an independent residual in the advance objective.
            cl = np.vstack([cl, reach.residual(r) * 42])
        return proposals, s, a, cl, budget_limits(r, a[7]) if feasible else None

    _, _, ys, cl, limits = trial(np.vstack([np.zeros(d), basis * scale]))
    base = ys[0][0, 0]
    short = min(goal + 2.4, base + (4.5 if anchor else 5))
    eq, iq = losses(ys, short, mode, cl, center=center)

    def deriv(t):
        return (t[:, 1:] - t[:, 0:1]) / scale

    tr = deriv(
        np.vstack(
            [
                ys[-3] / 85,
                ys[-2] / (36 if anchor else 32),
                ys[-1] / (0.7 if anchor else 0.62),
            ]
        )
    )
    J, D = deriv(eq), deriv(iq)
    reg = tr.T @ tr + np.eye(d) * (1 / rad**2 + 1.0)
    H = (
        J.T @ J + reg
        if anchor
        else J.T @ J + tr.T @ tr + np.eye(d) * (1 / rad**2 + 1.0)
    )
    grad = J.T @ eq[:, 0] + basis @ theta.ravel()
    walls = None
    if feasible:
        # Allow part of the available clearance to be spent per update. The
        # incumbent is feasible in this local model, including on a restart.
        intercept = np.minimum(0.0, limits[:, 0] * 0.55)
        walls = (intercept, deriv(limits))
    direction = solve_soft_qp(H, grad, iq[:, 0], D, rad, walls=walls)
    probes = d + 1

    def evaluate(delta):
        nonlocal probes
        probes += len(delta)
        p, s, y, c, checks = trial(delta)
        e, h = losses(y, short, mode, c, center=center)
        val = np.linalg.norm(np.vstack((e, h.clip(min=0))), axis=0)
        if graded:
            # Smooth severity of missed task constraints in addition to the
            # existing buffer penalties. Real contact loss stays prohibitive.
            misses = np.vstack(
                [
                    s["drift"] - 30,
                    s["slip"] - 30,
                    s["tail"] - 10,
                    (s["speed"] - 60) / 10,
                    s["error"] - 5,
                    y[7].max(0) / 0.1,
                ]
            )
            val += np.linalg.norm(misses.clip(min=0), axis=0) + 1000 * s["support_lost"]
        else:
            val += (
                1000 * (s["valid"] < PERIOD)
                + (2.5 if anchor else 3) * (~s["stood"])
                + 3 * (y[7].max(0) > -0.045)
            )
        return val, p, s, y, e, h, checks

    if anchor:
        dx = direction * min(1.0, rad * 2 / max(np.linalg.norm(direction), 1e-9))
        weights = np.array([1.2, 1, 0.7, 0.5, 0.35, 0.20, 0.10, 0.045, 0.02, 0])
        candidates = weights[:, None] * dx
        delta = candidates @ basis
    else:
        step = direction @ basis
        dx = step * min(1.0, rad * 1.8 / max(np.linalg.norm(step), 1e-9))
        weights = np.array([1.25, 1, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0])
        delta = weights[:, None] * dx
    cost, proposals, res, ny, ee, ii, checks = evaluate(delta)
    i = cost.argmin()
    start_cost = float(cost[-1])
    alpha = float(weights[i])
    corrected = False
    if probes_target is not None and probes_target not in (
        probes,
        probes + 4,
        probes + 8,
        probes + 12,
    ):
        raise ValueError("Probe counts do not match the feedback layer size")
    if anchor and (alpha < 0.5 if probes_target is None else probes_target > probes):
        # Refit the intercept at a few observed alternatives when the first
        # linear prediction was poor. Pay the simulation cost even in ablations.
        repairs = []
        for p in (1, 3, 5):
            if probes_target is not None and probes + len(repairs) >= probes_target:
                break
            if probes_target is None and res["valid"][p] < 130:
                continue
            q = candidates[p]
            e0 = ee[:, p] - J @ q
            i0 = ii[:, p] - D @ q
            adjusted = None
            if feasible:
                predicted = limits[:, 0] + walls[1] @ q
                adjusted = (
                    np.minimum(0.0, walls[0] + checks[:, p] - predicted),
                    walls[1],
                )
            sol = solve_soft_qp(
                H + reg,
                J.T @ e0 + basis @ theta.ravel() - reg @ q,
                i0,
                D,
                rad,
                walls=adjusted,
            )
            for beta, fine in zip(
                (1, 0.5, 0.25, 0.12), (1.1, 0.9, 0.75, 0.625), strict=True
            ):
                repairs.append(q + beta * (sol - q) if repair else q * fine)
        if repairs:
            newres = evaluate(np.asarray(repairs) @ basis)
            if newres[0].min() < cost[i]:
                cost, proposals, res, ny, ee, ii, checks = newres
                i = cost.argmin()
                corrected = repair
                alpha = (
                    0.43
                    if repair
                    else float((1, 0.5, 0.2)[i // 4] * (1.1, 0.9, 0.75, 0.625)[i % 4])
                )
    if probes_target is not None and probes != probes_target:
        raise RuntimeError("Unmatched number of simulated episodes")
    row = {k: float(v[i]) for k, v in res.items()}
    row["margin"] = float(-ny[7][:, i].max())
    row.update(
        cost=float(cost[i]),
        alpha=alpha,
        corrected=corrected,
        start_cost=start_cost,
        probes=probes,
    )
    return proposals[i], row, alpha


@torch.no_grad()
def train(
    web,
    weight,
    out,
    start,
    goal,
    mode="grow",
    steps=18,
    threads=7,
    seed=7,
    width=5,
    nsy=16,
    rebase=False,
    fixed=False,
    no_repair=False,
    skip=None,
    budget_from=None,
    feasible=False,
    features="pca",
    center=False,
    reach_web=None,
    self_modes=False,
    probe_scale=None,
    separate=False,
    graded=False,
):
    _library()
    torch.set_num_threads(1)
    if (
        goal < start
        or start < 160
        or not 1 <= nsy <= 20
        or not 1 <= width <= 12
        or steps < 1
        or threads < 1
        or (probe_scale is not None and not 0 < probe_scale < 1)
    ):
        raise ValueError("Expected a nondecreasing depth curriculum")
    anchor = mode in ("hold", "advance")
    if (center or reach_web is not None) and mode != "advance":
        raise ValueError(
            "Early balance and reach apply only to an advancing curriculum"
        )
    if not anchor and (skip or budget_from or no_repair):
        raise ValueError("Paired controls are for hold/advance only")
    schedule = None
    if budget_from is not None:
        schedule = [
            int(json.loads(line)["probes"])
            for line in budget_from.read_text().splitlines()
        ]
        if not schedule:
            raise ValueError("Missing trial budget")
        steps, fixed = len(schedule), True
    out.mkdir(exist_ok=False, parents=True)
    (out / "config.json").write_text(
        json.dumps(
            {
                "start": start,
                "goal": goal,
                "mode": mode,
                "steps": steps,
                "threads": threads,
                "seed": seed,
                "width": width,
                "nsy": nsy,
                "rebase": rebase,
                "fixed": fixed,
                "no_repair": no_repair,
                "skip": skip,
                "schedule": schedule,
                "feasible": feasible,
                "features": features,
                "self_modes": self_modes,
                "probe_scale": probe_scale,
                "separate": separate,
                "graded": graded,
                "center": center,
                "reach_web": reach_web is not None,
                "initial_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                "web_sha256": hashlib.sha256(web.read_bytes()).hexdigest(),
                "mujoco": mj.__version__,
            },
            indent=2,
        )
    )
    m = model()
    with np.load(web, allow_pickle=False) as data:
        x = stand_state(m, data)
    prior = SkillPolicy.load(weight)
    candidate = build(m, x, prior, start, goal, width, nsy, features, self_modes)
    candidate.layer.rebase = rebase
    theta = candidate.layer.w.numpy().astype(float)
    rng = np.random.default_rng(seed)
    t = time.monotonic()
    ref = test(m, x, lambda o: prior.act(o, 0.0), 1) if anchor else None
    reach = Reach(m, reach_web, goal) if reach_web is not None else None
    if reach is not None:
        print("Web landmarks (m)", reach.target, flush=True)
    radius = 0.08 if anchor else 0.075
    stalls = 0
    budget = 1 + int(anchor)
    with (out / "log.jsonl").open("w") as f:
        for k in range(steps):
            theta, row, alpha = move(
                m,
                x,
                candidate,
                goal,
                theta,
                radius,
                rng,
                threads,
                mode,
                reference=ref,
                repair=not no_repair,
                skip=skip,
                probes_target=schedule[k] if schedule is not None else None,
                feasible=feasible,
                center=center,
                reach=reach,
                separate=separate,
                graded=graded,
                scale=probe_scale
                or (
                    [0.00015, 0.000045, 0.0005, 0.000025]
                    if anchor
                    else [0.00015, 0.000045, 0.00065, 0.0015]
                )[stalls % 4],
            )
            budget += row["probes"]
            row.update(
                iteration=k + 1, steps=budget * PERIOD, seconds=time.monotonic() - t
            )
            net = candidate.apply(theta)
            torch.save(net.checkpoint(), out / "policy.pt")
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(
                k + 1,
                round(row["seconds"], 1),
                *[
                    f"{name}={v:.3f}"
                    for name, v in row.items()
                    if name
                    in (
                        "depth",
                        "tail",
                        "error",
                        "drift",
                        "slip",
                        "margin",
                        "alpha",
                        "cost",
                    )
                ],
                flush=True,
            )
            stalls = stalls + 1 if alpha < (0.065 if anchor else 0.1) else 0
            if anchor:
                radius = np.clip(
                    radius
                    * (1.22 if alpha >= 0.7 else (0.88 if alpha >= 0.23 else 0.6)),
                    0.006,
                    0.16,
                )
            else:
                radius = np.clip(
                    radius
                    * (1.2 if alpha >= 0.7 else (0.85 if alpha >= 0.25 else 0.55)),
                    0.006,
                    0.15,
                )
            reached = (
                mode in ("advance", "grow")
                and row["hit"]
                and row["margin"] > (0.08 if anchor else 0.12)
            )
            if not fixed and (stalls >= 4 or reached):
                break
    net = SkillPolicy.load(out / "policy.pt")
    row = audit(m, x, net, goal, 3, out=out / f"{goal}.npz")
    (out / "results.json").write_text(json.dumps(row, indent=2))
    print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "weight", "out"):
        p.add_argument(name, type=Path)
    for name in ("start", "goal"):
        p.add_argument(name, type=int)
    p.add_argument(
        "--mode", choices=["grow", "margin", "hold", "advance"], default="grow"
    )
    for key, default in [
        ("steps", 18),
        ("threads", 7),
        ("seed", 7),
        ("width", 5),
        ("nsy", 16),
    ]:
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--no-repair", action="store_true")
    p.add_argument(
        "--separate",
        action="store_true",
        help="Estimate the effect of each hidden state feature separately",
    )
    p.add_argument(
        "--graded",
        action="store_true",
        help="Use continuous task failure severity for training only",
    )
    p.add_argument(
        "--self-modes",
        action="store_true",
        help="Replace difference synergies with orthogonal modes of the actor's own commands",
    )
    p.add_argument(
        "--probe-scale",
        type=float,
        help="Use this constant perturbation for local sensitivity estimation",
    )
    p.add_argument(
        "--reach-web",
        type=Path,
        help="Use Web head and wrist positions as soft training scores",
    )
    p.add_argument(
        "--center",
        action="store_true",
        help="Learn to conserve horizontal balance before the previous depth becomes limiting",
    )
    p.add_argument("--features", choices=["pca", "smooth", "local"], default="pca")
    p.add_argument(
        "--feasible",
        action="store_true",
        help="Use all control ticks to keep the proposed weight update inside the existing test margins",
    )
    p.add_argument("--skip", choices=["state", "symmetry", "posture"])
    p.add_argument(
        "--budget-from",
        type=Path,
        help="Match the probe count of each iteration in this log.jsonl",
    )
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--rebase", action="store_true")
    train(**vars(p.parse_args()))
