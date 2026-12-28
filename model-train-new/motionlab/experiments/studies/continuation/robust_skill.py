"""Update one state-feedback layer across multiple continuously sampled commands.

The state, depth and controls are always recurrent physical rollouts. Only
training uses a local model of how a small network update affects their scores.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj, model
from motionlab.data.optimization import solve_soft_qp
from motionlab.experiments.studies._shared.demonstration import excitation_noise
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import test
from motionlab.experiments.studies._shared.skill_model import (
    SkillPolicy,
    explore,
    summary,
)
from motionlab.experiments.studies.continuation.continuation import (
    closure,
    losses,
    observe,
)
from motionlab.infra.native_batch import _library


class FeedbackTrials:
    def __init__(self, net):
        self.net = net

    def decode(self, obs, cmd, params):
        return self.net.act(obs, cmd.flatten(), last_weight=params)


def commands(head, rng, fixed):
    # Stratified subranges, plus the high end so it cannot silently regress.
    f = np.array([0.375, 0.625, 0.875, 1.0])
    if not fixed:
        f[:-1] += rng.uniform(-0.125, 0.125, 3)
    return head.low + f * (head.high - head.low)


def step(m, x, net, ref, goals, rng, rad, threads, scale, errors=None):
    head = net.extra[-1]
    theta = head.w.detach().numpy().astype(float)
    n = theta.size
    probes = 12
    b = np.linalg.qr(rng.normal(size=(n, probes)))[0].T
    k = len(goals)

    def batch(changes):
        weights = theta.ravel() + changes @ b
        w = torch.tensor(weights.reshape(-1, *theta.shape), dtype=torch.float32)
        targets = np.tile(goals, len(changes))
        r = explore(
            m,
            x,
            FeedbackTrials(net),
            targets,
            w.repeat_interleave(k, dim=0),
            threads,
            errors=np.tile(errors, (1, len(changes), 1))
            if errors is not None
            else None,
        )
        s = summary(r, targets)
        raw = observe(m, r, s)
        cl = closure(m, r, ref, net)
        eq, iq = losses(raw, targets + 2.5, "hold", cl)
        margin = -raw[7].max(0)
        cost = np.linalg.norm(np.vstack((eq, iq.clip(min=0))), axis=0)
        cost += (
            1000 * (s["valid"] < PERIOD) + 2.5 * (~s["stood"]) + 3 * (margin < 0.045)
        )
        cost = cost.reshape(-1, k)
        trust = np.vstack([raw[-3] / 85, raw[-2] / 36, raw[-1] / 0.7])

        def stack(y):
            return (
                y.reshape(len(y), -1, k).transpose(2, 0, 1).reshape(-1, len(changes))
                / k**0.5
            )

        return weights, cost, stack(eq), stack(iq), stack(trust), s, margin

    probe = batch(np.vstack((np.zeros(probes), scale * np.eye(probes))))
    _, cost, e, i, t, _, _ = probe

    def diff(y):
        return (y[:, 1:] - y[:, :1]) / scale

    j, g, u = diff(e), diff(i), diff(t)
    h = j.T @ j + u.T @ u + np.eye(probes) * (1 + 1 / rad**2)
    y = solve_soft_qp(h, j.T @ e[:, 0] + b @ theta.ravel(), i[:, 0], g, rad)
    y *= min(1.0, 2 * rad / max(1.0e-10, np.linalg.norm(y)))
    fraction = np.array([1.2, 1.0, 0.55, 0.26, 0.12, 0.05, 0.0])
    w, actual, _, _, _, s, margin = batch(fraction[:, None] * y)
    best = np.linalg.norm(actual, axis=1).argmin()
    idx = slice(best * k, (best + 1) * k)
    head.w.copy_(torch.tensor(w[best].reshape(theta.shape)))
    return {
        "goals": goals.tolist(),
        "before": cost[0].tolist(),
        "after": actual[best].tolist(),
        "depth": s["depth"][idx].tolist(),
        "knee_error": s["error"][idx].tolist(),
        "margin": margin[idx].tolist(),
        "hits": int((s["hit"][idx] & (margin[idx] >= 0)).sum()),
        "alpha": float(fraction[best]),
        "probes": k * (probes + 1 + len(fraction)),
    }


@torch.no_grad()
def train(
    web, weight, out, seed=7, steps=4, threads=5, fixed=False, errors=False, upper=False
):
    _library()
    torch.set_num_threads(1)
    m = model()
    with np.load(web, allow_pickle=False) as w:
        x = stand_state(m, w)
    net = SkillPolicy.load(weight)
    if not net.extra or net.extra[-1].w.numel() < 12 or steps <= 0 or threads < 1:
        raise ValueError("Need an extended feedback layer, positive steps and threads")
    out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "seed": seed,
        "steps": steps,
        "fixed": fixed,
        "errors": errors,
        "upper": upper,
        "threads": threads,
        "mujoco": mj.__version__,
        "initial_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    start = time.monotonic()
    ref = test(m, x, lambda obs: net.act(obs, 0.0), 1)
    rng = np.random.default_rng(seed)
    contexts = np.random.default_rng(seed + 23000)
    rad = 0.035
    count = 1
    with (out / "log.jsonl").open("w") as f:
        for t in range(steps):
            goals = commands(net.extra[-1], contexts, fixed)
            if upper:
                goals = net.extra[-1].high - 0.25 * (net.extra[-1].high - goals)
            noise = None
            if errors:
                # Each perturbation of feedback weights faces the exact same
                # excitation errors. Last lane always verifies a clean squat.
                noise = excitation_noise(
                    [3 * t + 1, 3 * t + 2, 3 * t + 3, 0], PERIOD, seed + 401000
                ) * min(1.0, (t + 1) / (steps * 0.75))
            r = step(m, x, net, ref, goals, rng, rad, threads, 0.00015, noise)
            count += r["probes"]
            r.update(
                iteration=t + 1, steps=PERIOD * count, seconds=time.monotonic() - start
            )
            rad = float(
                np.clip(rad * (1.1 if r["alpha"] >= 0.5 else 0.75), 0.005, 0.07)
            )
            torch.save(net.checkpoint(), out / "policy.pt")
            print(json.dumps(r, allow_nan=False), file=f, flush=True)
            print(
                t + 1,
                round(r["seconds"], 1),
                r["alpha"],
                r["hits"],
                np.round(r["depth"], 2),
                np.round(r["knee_error"], 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "weight", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--errors", action="store_true")
    p.add_argument("--upper", action="store_true")
    for name, value in [("threads", 5), ("steps", 4), ("seed", 7)]:
        p.add_argument("--" + name, type=int, default=value)
    train(**vars(p.parse_args()))
