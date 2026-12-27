"""One stochastic decision per squat. Train depth sensitivity by clipped PPO.

The motor network still computes all 354 commands afresh at every control tick.
The contextual policy only samples a scalar modulation of its feedback weights.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from conditional import audit, code
from demonstrations import stand_state
from environment import PERIOD
from native_batch import _library
from physics import independent, mj, model
from skill_policy import SkillPolicy, explore, summary


def clearance(m, run):
    idx = independent(m)
    q = run["states"][:, :, m.jnt_qposadr[idx]]
    lo, hi = m.jnt_range[idx].T
    return np.rad2deg(np.minimum(q.min(0) - lo, hi - q.max(0)).min(1))


def value(s, goal, margin, *, skip=None, period=PERIOD):
    # Terminal return, in addition to the step-wise PPO experiment.
    r = -np.sqrt(1 + ((s["depth"] - goal - 2.5) / 2) ** 2)
    if skip != "control":
        r -= np.minimum(s["tail"] / 12 + s["speed"] / 100 + s["error"] / 7, 25)
        r += s["stood"] * 3
    if skip != "margin":
        r -= np.clip((0.12 - margin) * 6, 0, 15)
    if skip != "success":
        r += 1.5 * (s["hit"] & (margin > 0))
    return np.where(
        s["valid"] == period, r, np.minimum(r, -30 - 20 * (1 - s["valid"] / period))
    )


def command_update(net, c, eps, returns, sigma, linear=False):
    """Clipped likelihood of the one sampled latent, independent of the motor tick count."""
    count = eps.shape[1]
    old = net.command_gain(c).detach()
    adv = returns - returns.mean(1, keepdim=True)
    adv = adv / adv.square().mean(1, keepdim=True).sqrt().clamp_min(1.0e-4)
    # Precondition the two coefficients by the exact empirical Fisher matrix.
    design = torch.stack((torch.ones_like(c), 1.0 - c), 1)
    if linear:
        design = design[:, :1]
    precond = torch.linalg.pinv(design.T @ design / len(c))
    params = [net.gain] if linear else [net.gain, net.curvature]
    params0 = torch.stack(params).detach()
    with torch.enable_grad():
        for _ in range(4):
            delta = (net.command_gain(c) - old)[:, None] / sigma
            ratios = (eps * delta - 0.5 * delta.square()).clamp(-15, 15).exp()
            loss = -torch.minimum(ratios * adv, ratios.clamp(0.8, 1.2) * adv).mean()
            grad = torch.stack(torch.autograd.grad(loss, params))
            with torch.no_grad():
                step = (
                    torch.stack(params) - params0 - 0.18 * sigma**2 * (precond @ grad)
                )
                rms = (design @ step).square().mean().sqrt() / sigma
                step /= max(1.0, float(rms) / 0.42)
                for p, new in zip(params, params0 + step, strict=True):
                    p.copy_(new)
    delta = (net.command_gain(c).detach() - old)[:, None] / sigma
    log_ratio = eps * delta - 0.5 * delta.square()
    ratio = log_ratio.exp()
    return {
        "kl": delta.square().mean().item() / 2,
        "clip": float((abs(ratio - 1) > 0.2).float().mean()),
        "actor_loss": -float(
            torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        ),
        "actions": count * len(c),
    }


class LastLayer:
    """Explore one stochastic gain of the latest layer, keeping every earlier layer."""

    def __init__(self, net):
        self.net = net

    def decode(self, obs, cmd, draws):
        return self.net.act(obs, cmd.flatten(), last_gain=draws.flatten())


def fit(
    web,
    weight,
    out,
    seed=7,
    steps=34,
    pairs=4,
    threads=6,
    skip=None,
    resume=False,
    last=False,
    fixed_commands=False,
):
    if min(pairs, threads, steps) < 1:
        raise ValueError("Need positive pairs, threads and steps")
    _library()
    torch.set_num_threads(1)
    m = model()
    with np.load(web, allow_pickle=False) as z:
        x = stand_state(m, z)
    net = SkillPolicy.load(weight)
    if bool(net.extra) != last or (last and resume):
        raise ValueError(
            "Use --last alone for an extended policy and --resume only for the original command pair"
        )
    out.mkdir(parents=True, exist_ok=False)
    net.requires_grad_(False)
    # Transfer the policy direction, discard its scale and command calibration.
    if not resume and not last:
        net.slope.div_(net.slope.norm().clamp_min(1.0e-7))
    head = net.extra[-1] if last else net
    decoder = LastLayer(net) if last else net
    for p in (head.gain, head.curvature):
        if not resume and not last:
            p.zero_()
        p.requires_grad_(True)
    rng = torch.Generator().manual_seed(seed)
    contexts = np.random.default_rng(seed + 23000)
    targets = np.array([140.0, 160.0])
    c = torch.tensor(code(targets), dtype=torch.float32)
    goals = np.repeat(targets, 2 * pairs + 1)
    torch.save(net.checkpoint(), out / "0.pt")
    (out / "config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "steps": steps,
                "pairs": pairs,
                "threads": threads,
                "skip": skip,
                "resume": resume,
                "last": last,
                "fixed_commands": fixed_commands,
                "weight": weight.name,
                "initial_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
                "web_sha256": hashlib.sha256(web.read_bytes()).hexdigest(),
                "mujoco": mj.__version__,
            },
            indent=2,
        )
    )
    start = time.monotonic()
    with (out / "log.jsonl").open("w") as f:
        for k in range(steps):
            if last:
                fractions = np.array([0.375, 0.625, 0.875, 1.0])
                if not fixed_commands:
                    fractions[:-1] += contexts.uniform(-0.125, 0.125, 3)
                targets = head.low + (head.high - head.low) * fractions
                c = head.local(torch.tensor(code(targets), dtype=torch.float32))
                goals = np.repeat(targets, 2 * pairs + 1)
            sigma = float(
                (0.35 if last else (0.019 if resume else 0.087))
                * (0.058 ** min(1.0, max(0.0, (k - steps * 0.39) / (steps * 0.55))))
            )
            e = torch.randn((len(c), pairs), generator=rng)
            eps = torch.cat((e, -e), 1)
            draws = torch.cat((torch.zeros_like(e[:, :1]), eps), 1)
            latent = head.command_gain(c).detach()[:, None] + sigma * draws
            w = (
                latent.flatten()
                if last
                else (c[:, None] * latent).reshape(-1, 1, 1) * net.slope
            )
            r = explore(m, x, decoder, goals, w, threads)
            s = summary(r, goals)
            margin = clearance(m, r)
            rew = value(s, goals, margin, skip=skip).reshape(len(c), -1)
            metrics = command_update(
                head,
                c,
                eps,
                torch.tensor(rew[:, 1:], dtype=torch.float32),
                sigma,
                skip == "curve",
            )
            row = dict(
                update=k + 1,
                steps=(k + 1) * len(goals) * PERIOD,
                seconds=time.monotonic() - start,
                sigma=sigma,
                goals=targets.tolist(),
                before=s["depth"][:: 2 * pairs + 1].tolist(),
                ret=rew[:, 1:].mean(1).tolist(),
                hit=(s["hit"] & (margin > 0))
                .reshape(len(c), -1)[:, 1:]
                .sum(1)
                .tolist(),
                gain=head.gain.item(),
                curve=head.curvature.item(),
                **metrics,
            )
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(
                k + 1,
                round(row["seconds"], 2),
                np.round(row["before"], 2),
                row["hit"],
                round(row["gain"], 5),
                round(row["curve"], 5),
                flush=True,
            )
    torch.save(net.checkpoint(), out / "policy.pt")
    net = SkillPolicy.load(out / "policy.pt")
    tests = (120, 140, 160, 130, 150)
    if last:
        tests = sorted({120, 140, 160, *map(int, np.linspace(head.low, head.high, 5))})
    rows = [audit(m, x, net, g, 3, out=out / f"{g}.npz") for g in tests]
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    print(
        [
            (r["goal"], round(r["depth"], 2), r["consecutive"], r["joint_excess"])
            for r in rows
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "weight", "out"):
        parser.add_argument(name, type=Path)
    for name, default in [("seed", 7), ("steps", 34), ("threads", 6), ("pairs", 4)]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--last", action="store_true")
    parser.add_argument("--fixed-commands", action="store_true")
    parser.add_argument("--skip", choices=["control", "success", "margin", "curve"])
    fit(**vars(parser.parse_args()))
