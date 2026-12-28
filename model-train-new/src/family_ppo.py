"""Train an active or multiplicative muscle actor after the multi-stance Student.

One RL decision is a stochastic vector in a learned basis. At every lower-level
decision the network recomputes that basis, the original command and feedback.
The only signal delivered to physics is the resulting 354-channel excitation.
"""

import argparse
import hashlib
import json
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn

from conditioned_motor import FamilyMotor, measurements
from deep_ppo import head, update
from demonstrations import stand_state
from family_study import key, store
from muscle_batch import backend, credit
from physics import mj
from subjects import Shape, build, standing


class FamilyActor(nn.Module):
    def __init__(self, student, mode, sigma, interval, scale):
        super().__init__()
        if (
            mode not in {"gain", "active", "strength", "response"}
            or min(sigma, interval, scale) <= 0
        ):
            raise ValueError("Invalid stochastic action settings")
        self.student = student.float().eval().requires_grad_(False)
        self.mode = mode
        self.modes = self.student.body.axes.shape[1] // self.student.body.base.shape[1]
        self.sigma = sigma
        self.interval = interval
        self.scale = scale
        if self.episodic:
            if student.response_map is None:
                raise ValueError("Need a family with learned response factors")
            self.modes = student.response_context.shape[1]
            width = 4 * len(student.origin)
            self.policy = nn.Linear(width, self.modes, bias=False)
            self.critic = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.policy.weight)
            nn.init.zeros_(self.critic.weight)
            return
        width = (
            len(student.body.center)
            + len(student.body.base)
            + self.modes
            + len(student.origin)
        )
        self.policy = head(width, self.modes)
        self.critic = head(width, 1)
        for net in (self.policy, self.critic):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    @property
    def episodic(self):
        return self.mode in {"strength", "response"}

    def context(self, c):
        return self.student.encode(c), (
            c.to(self.student.origin) - self.student.origin
        ) / self.student.units

    def sense(self, state, context, memory=None):
        latent, condition = context
        if self.episodic:
            u, h, error, base = self.student(state, latent, memory, details="response")
            signed = torch.cat((condition.relu(), (-condition).relu()), -1)
            features = torch.cat((signed, signed.square()), -1)
            return features, u, latent[..., -self.modes :], base, error, h
        u, h, axes, projection, error = self.student(
            state, latent, memory, details=True
        )
        features = torch.cat(
            [error.tanh(), h, (100 * projection).tanh(), condition], -1
        )
        return features, u, axes, projection, h

    def decode(self, signal, choice):
        if self.episodic:
            _, u, factors, base, error, h = signal
            if self.mode == "strength":
                strength = choice.sum(-1, keepdim=True) / self.modes**0.5
                return (u + strength * (u - base)).clamp(0.0, 1.0)
            return self.student.respond(h, error, base, factors * (1.0 + choice))[0]
        _, u, axes, projection, _ = signal
        effect = projection if self.mode == "gain" else self.scale
        return (u + (axes * (effect * choice)[..., None, :]).sum(-1)).clamp(0.0, 1.0)

    @torch.no_grad()
    def controller(self, c, *, feedback=True):
        if not feedback:
            raise ValueError("Use the original Student for feedback ablations")
        context = self.context(torch.as_tensor(c))
        memory = None
        held = None
        count = 0

        def forward(state):
            nonlocal memory, held, count
            signal = self.sense(state, context, memory)
            memory = signal[-1]
            if count % self.interval == 0:
                held = self.policy(signal[0])
            count += 1
            return self.decode(signal, held)

        return forward

    def save(self, path, meta):
        torch.save(
            {
                "architecture": "family-ppo-v1",
                "meta": meta,
                "mode": self.mode,
                "sigma": self.sigma,
                "interval": self.interval,
                "scale": self.scale,
                "state": self.state_dict(),
            },
            path,
        )

    @classmethod
    def from_record(cls, record):
        if (
            record["architecture"] != "family-ppo-v1"
            or record["meta"]["mujoco"] != mj.__version__
        ):
            raise ValueError("Wrong actor or physics version")
        sd = record["state"]
        student = FamilyMotor.from_state(
            {k[8:]: v for k, v in sd.items() if k.startswith("student.")}
        )
        actor = cls(
            student, **{k: record[k] for k in ("mode", "sigma", "interval", "scale")}
        )
        actor.load_state_dict(sd)
        return actor, record["meta"]


def paired_returns(values):
    """Center within matched orientations of an antithetic exploration pair."""
    if values.ndim != 1 or len(values) % 2:
        raise ValueError("Paired comparisons need two equal groups")
    a, b = values.chunk(2)
    return torch.cat((a - b, b - a)) * 0.5


def projected_update(net, obs, actions, returns):
    """Clipped PPO with the empirical Fisher of a contextual Gaussian policy.

    By default one action per trajectory. Like command_ppo.command_update,
    precondition the final linear layer only on the observed span. Bound the
    actual KL on the batch rather than bounding the norm of raw weights.
    """
    with torch.no_grad():
        design = obs.double()
        design_inverse = torch.linalg.pinv(design, rtol=1.0e-5)
        target = returns.double().unsqueeze(-1)
        value = design_inverse @ target
        net.critic.weight.copy_(value.T)
        residual = (target - design @ value).flatten()
        adv = residual / residual.square().mean().sqrt().clamp_min(1.0e-5)
        parameter = net.policy.weight
        initial = parameter.detach().clone()
        old = net.policy(obs).double()
        eps = (actions.double() - old) / net.sigma
    for _ in range(4):
        delta = (net.policy(obs).double() - old) / net.sigma
        ratio = (delta * eps - 0.5 * delta.square()).sum(-1).clamp(-18, 18).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        grad = torch.autograd.grad(loss, parameter)[0]
        with torch.no_grad():
            natural = (grad.double() @ design_inverse) @ design_inverse.T * len(obs)
            step = parameter.double() - initial - 0.18 * net.sigma**2 * natural
            rms = (design @ step.T / net.sigma).square().sum(-1).mean().sqrt()
            step /= torch.clamp_min(rms / 0.42, 1.0)
            parameter.copy_(initial + step)
    with torch.no_grad():
        delta = (net.policy(obs).double() - old) / net.sigma
        kl = 0.5 * delta.square().sum(-1)
        ratio = ((delta * eps).sum(-1) - kl).clamp(-18, 18).exp()
        return {
            "kl": kl.mean().item(),
            "clip": (abs(ratio - 1) > 0.2).float().mean().item(),
            "actor": -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            .mean()
            .item(),
            "critic_mse": residual.square().mean().item(),
            "decisions": len(obs),
        }


@torch.no_grad()
def sample(world, net, meta, start, c, eps, noise, *, baseline=False, paired=False):
    period, block = meta["period"], meta["block"]
    x = world.start(start)
    context = net.context(c)
    obs, actions, magnitudes, means, times, records = [], [], [], [], [], []
    memory = None
    for t in range(period):
        if t % block == 0:
            signal = net.sense(x, context, memory)
            memory = signal[-1]
            if (t // block) % net.interval == 0:
                mean = net.policy(signal[0])
                token = mean + net.sigma * eps[len(times)]
                obs.append(signal[0])
                actions.append(token)
                times.append(t)
            u = net.decode(signal, token)
            if baseline:
                # Must be exactly the same neural decisions as a Student.
                u = signal[1]
            magnitudes.append((u - signal[1]).square().mean(-1))
            means.append((net.decode(signal, mean) - signal[1]).square().mean(-1))
            u = u.to(world.dtype)
        x, measurement = world.step((u + noise[t]).clamp(0.0, 1.0))
        records.append(measurement)
    measures = torch.stack(records)
    if not torch.isfinite(measures).all():
        raise ValueError("Invalid physical measurement")
    outcome = credit(measures, meta["goal"])
    starts = torch.as_tensor(times, device=x.device)[:, None]
    mask = starts <= outcome["valid"]
    active = (
        torch.arange(0, period, block, device=x.device)[:, None] <= outcome["valid"]
    )
    reward = outcome["score"].float() / 50.0
    if paired:
        reward = paired_returns(reward)
    reports = {
        "returns": outcome["score"].mean().item(),
        "valid": outcome["valid"].sum().item(),
        "motor_samples": active.sum().item(),
        "successes": outcome["hit"].sum().item(),
        "motor_rms": torch.stack(magnitudes)[active].mean().sqrt().item(),
        "mean_rms": torch.stack(means)[active].mean().sqrt().item(),
        "episodes": len(c),
        "decisions": mask.sum().item(),
        "pair_contrasts": (
            outcome["hit"][: len(c) // 2] != outcome["hit"][len(c) // 2 :]
        )
        .sum()
        .item(),
    }
    return (
        (
            torch.stack(obs)[mask],
            torch.stack(actions)[mask],
            reward.expand(len(times), -1)[mask],
        ),
        reports,
        outcome,
    )


def load_starts(m, web, widths, s, device, dtype):
    initial = torch.as_tensor(
        np.stack([stand_state(m, standing(m, web, w)) for w in widths])
    )
    condition = torch.as_tensor(
        np.stack([measurements(m, row.numpy()) for row in initial])
    )
    for w, actual in zip(widths, condition[:, 0], strict=True):
        if abs(w - actual.item() * 1000) > 0.5:
            raise ValueError("Wrong heel distance")
    return initial.to(device=device, dtype=dtype), condition.to(device)


def training_batch(x, c, pairs, index, meta, net, generator, low, high, extra=None):
    ids = (torch.arange(pairs, device=x.device) + index * pairs) % len(c)
    order = ids.repeat(2)
    # Physics precision must not alter the random experiment. On a common
    # device, a float32 draw would also shift the generator for future actions.
    sigma = torch.linspace(low, high, pairs, device=x.device, dtype=torch.float64)
    # Cycle the motor error schedule independently from the body conditions.
    sigma = sigma.roll(index)
    vals = torch.randn(
        (meta["period"], pairs, net.student.body.base.shape[1]),
        device=x.device,
        generator=generator,
        dtype=torch.float64,
    )
    noise = (vals * sigma[None, :, None]).to(x.dtype).repeat(1, 2, 1)
    dt = meta["block"] * net.interval
    n = (meta["period"] + dt - 1) // dt
    eps = torch.randn(
        (n if extra is None else 1, pairs, net.modes),
        generator=generator,
        device=x.device,
    )
    if extra is not None and n > 1:
        # The matched episode-level arm consumes the same first action and
        # leaves the main generator at the same offset for the next round.
        rest = torch.randn((n - 1, pairs, net.modes), generator=extra, device=x.device)
        eps = torch.cat((eps, rest), 0)
    return x[order], c[order], torch.cat([eps, -eps], dim=1), noise


def subject_groups(conditions, widths, shape, pairs, all_subjects):
    """Keep the same policy for every independently compiled anatomy."""
    if not all_subjects:
        s = Shape(*shape)
        if not widths or len(set(widths)) != len(widths):
            raise ValueError("Supply unique training widths, or use --all-subjects")
        if any(key(w, s) not in conditions for w in widths):
            raise ValueError("Cannot train on evaluation conditions")
        return [(s, list(widths), pairs)]
    if widths or Shape(*shape) != Shape():
        raise ValueError("--all-subjects cannot take a width or shape override")
    if (
        not conditions
        or pairs % len(conditions)
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError("Use an equal integer number of pairs per unique condition")
    grouped = {}
    for name in conditions:
        w, f, t, l = name.split("-")
        s = Shape(float(f), float(t), float(l))
        if key(int(w), s) != name:
            raise ValueError("Unexpected subject label")
        grouped.setdefault(s, []).append(int(w))
    return [
        (s, sorted(ww), len(ww) * (pairs // len(conditions)))
        for s, ww in grouped.items()
    ]


def pool_rollouts(results):
    """Pair and mask within each body before pooling the on-policy samples."""
    if len(results) == 1:
        return results[0]
    data, reports, outcomes = zip(*results, strict=True)
    training = tuple(torch.cat(cols) for cols in zip(*data, strict=True))
    report = {name: sum(r[name] for r in reports) for name in reports[0]}
    report["returns"] = (
        sum(r["returns"] * r["episodes"] for r in reports) / report["episodes"]
    )
    for name in ("motor_rms", "mean_rms"):
        report[name] = (
            sum(r[name] ** 2 * r["motor_samples"] for r in reports)
            / report["motor_samples"]
        ) ** 0.5
    values = {name: torch.cat([v[name] for v in outcomes]) for name in outcomes[0]}
    return training, report, values


def train(
    weights,
    web,
    out,
    widths,
    mode,
    shape=(1.0, 1.0, 1.0),
    device="native",
    threads=4,
    pairs=8,
    updates=16,
    paired=False,
    seed=7,
    low=0.00125,
    high=0.00175,
    sigma=0.1,
    interval=4,
    scale=0.01,
    lr=0.0001,
    redraw=False,
    all_subjects=False,
):
    if (
        min(threads, pairs, updates) < 1
        or not 0 <= low <= high <= 1
        or updates * pairs < len(widths or [])
    ):
        raise ValueError("Invalid sampling or insufficient budget for all conditions")
    torch.manual_seed(seed)
    student, meta = FamilyMotor.load(weights)
    plan = subject_groups(meta["conditions"], widths, shape, pairs, all_subjects)
    actor = FamilyActor(student, mode, sigma, interval, scale)
    if redraw and not actor.episodic:
        raise ValueError("Redraw ablation requires response or strength")
    if actor.episodic and not redraw:
        actor.interval = interval = (meta["period"] + meta["block"] - 1) // meta[
            "block"
        ]
    if device == "native":
        scope = nullcontext()
    else:
        from warp_batch import warp_scope

        scope = warp_scope(device)
    setting = {
        "mode": mode,
        "pairs": pairs,
        "updates": updates,
        "seed": seed,
        "low": low,
        "high": high,
        "scale": scale,
        "paired": paired,
        "redraw": redraw,
        "device": device,
        "threads": threads,
        "sigma": sigma,
        "interval": interval,
        "lr": lr,
        "shape": None if all_subjects else list(shape),
        "widths": widths,
        "groups": [
            {"shape": list(s.values()), "widths": ww, "pairs": n} for s, ww, n in plan
        ],
        "student": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "period": meta["period"],
        "block": meta["block"],
        "goal": meta["goal"],
        "mujoco": mj.__version__,
    }
    with scope, ExitStack() as closing:
        groups = []
        for s, ww, n in plan:
            m = build(s)
            world = backend(m, 2 * n, threads, device)
            closing.callback(world.close)
            actor = actor.to(world.device)
            x, c = load_starts(m, web, ww, s, world.device, world.dtype)
            with torch.no_grad():
                context = actor.context(c)
                signal = actor.sense(x, context)
                first = actor.decode(signal, actor.policy(signal[0]))
                if not torch.equal(first, actor.student(x, context[0])[0]):
                    raise ValueError("Zero actor changes the original excitation")
            groups.append((world, x, c, n))
        out.mkdir(exist_ok=False, parents=True)
        store(out / "config.json", setting)
        print("started", setting, flush=True)
        actor.save(out / "zero.pt", meta)
        fit(actor, groups, meta, setting, out)


def fit(actor, groups, meta, settings, out):
    opt = torch.optim.Adam(
        [
            {"params": actor.policy.parameters(), "lr": settings["lr"]},
            {"params": actor.critic.parameters(), "lr": 0.0005},
        ],
        eps=1.0e-5,
    )
    device = groups[0][1].device
    generator = torch.Generator(device=device).manual_seed(settings["seed"] + 97)
    extra = (
        torch.Generator(device=device).manual_seed(settings["seed"] + 157)
        if settings["redraw"]
        else None
    )
    start = time.monotonic()
    curve = []
    with (out / "learning.jsonl").open("w") as log:
        for i in range(settings["updates"]):
            t0 = time.monotonic()
            results = []
            for world, x, c, n in groups:
                batch = training_batch(
                    x,
                    c,
                    n,
                    i,
                    meta,
                    actor,
                    generator,
                    settings["low"],
                    settings["high"],
                    extra,
                )
                results.append(
                    sample(world, actor, meta, *batch, paired=settings["paired"])
                )
            training, report, values = pool_rollouts(results)
            sampled = time.monotonic()
            stats = (
                projected_update(actor, *training)
                if actor.episodic
                else update(actor, opt, *training)
            )
            t1 = time.monotonic()
            row = dict(
                update=i + 1,
                steps=(i + 1) * report["episodes"] * meta["period"],
                seconds=t1 - start,
                rollout_s=sampled - t0,
                update_s=t1 - sampled,
                **report,
            )
            row.update(stats)
            if not all(np.isfinite(v) for v in row.values()):
                raise ValueError("Nonfinite training telemetry")
            row["valid_by_lane"] = values["valid"].tolist()
            row["pass_by_lane"] = values["hit"].int().tolist()
            row["depth_by_lane"] = values["depth"].tolist()
            row["score_by_lane"] = values["score"].tolist()
            if actor.episodic:
                first = torch.cat([d[0][: r["episodes"]] for d, r, _ in results])
                row["conditional_mean"] = actor.policy(first).detach().tolist()
            curve.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                row["steps"],
                report["successes"],
                report["valid"],
                round(row["kl"], 6),
                round(report["motor_rms"], 7),
                round(report["mean_rms"], 7),
                round(t1 - start, 2),
                flush=True,
            )
            if i + 1 in {settings["updates"] // 2, settings["updates"]}:
                actor.save(
                    out / ("policy.pt" if i + 1 == settings["updates"] else "half.pt"),
                    meta,
                )
    store(
        out / "summary.json",
        {
            "steps": curve[-1]["steps"],
            "updates": len(curve),
            "valid": sum(v["valid"] for v in curve),
            "seconds": curve[-1]["seconds"],
            "decisions": sum(v["decisions"] for v in curve),
            "episodes": sum(v["episodes"] for v in curve),
            "successes": sum(v["successes"] for v in curve),
            "motor_rms": np.mean([v["motor_rms"] for v in curve]),
            "mean_rms": np.mean([v["mean_rms"] for v in curve]),
            "kl": np.mean([v["kl"] for v in curve]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "web", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--mode", choices=["gain", "active", "strength", "response"], required=True
    )
    p.add_argument("--paired", action="store_true")
    p.add_argument(
        "--redraw",
        action="store_true",
        help="Refresh contextual exploration every interval",
    )
    p.add_argument("--widths", type=int, nargs="+")
    p.add_argument(
        "--all-subjects",
        action="store_true",
        help="Train one policy on every admitted Student condition",
    )
    p.add_argument("--shape", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    p.add_argument("--device", default="native", help="native, cpu (Warp) or cuda:N")
    for k, v in {
        "threads": 4,
        "pairs": 8,
        "updates": 16,
        "seed": 7,
        "low": 0.00125,
        "high": 0.00175,
        "sigma": 0.1,
        "interval": 4,
        "scale": 0.01,
        "lr": 0.0001,
    }.items():
        p.add_argument("--" + k, type=type(v), default=v)
    train(**vars(p.parse_args()))
