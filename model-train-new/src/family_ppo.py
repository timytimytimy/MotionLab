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
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from conditioned_motor import FamilyMotor, measurements
from deep_ppo import head, update
from demonstrations import stand_state
from family_study import compare, key, store
from muscle_batch import backend, credit
from physics import mj
from subjects import Shape, build, standing

TRANSFER = {"options", "transfer"}
MODES = ("gain", "active", "strength", "response", "blend", "options", "transfer")


class FamilyActor(nn.Module):
    def __init__(
        self, student, mode, sigma, interval, scale, local=False, patterns=None
    ):
        super().__init__()
        if mode not in MODES or min(sigma, interval, scale) <= 0:
            raise ValueError("Invalid stochastic action settings")
        self.student = student.float().eval().requires_grad_(False)
        self.mode = mode
        self.count = 0
        self.local = local
        if local and not self.episodic:
            raise ValueError("Local body code only applies to contextual policies")
        self.modes = self.student.body.axes.shape[1] // self.student.body.base.shape[1]
        self.sigma = sigma
        self.interval = interval
        self.scale = scale
        if self.episodic:
            if student.response_map is None:
                raise ValueError("Need a family with learned response factors")
            self.modes = student.response_context.shape[1]
            width = 4 * len(student.origin)
            if local:
                width += student.encoder.shape[1]
            outputs = self.modes
            if mode in TRANSFER:
                if (
                    patterns is None
                    or patterns.ndim != 2
                    or patterns.shape[1] != self.modes
                    or not len(patterns)
                ):
                    raise ValueError("Need measured feedback vectors")
                self.register_buffer("patterns", patterns.detach().float())
                # Action 0 retains the online Student, action 1 uses the shared
                # response. All other vectors come from training, never a test.
                self.count = 1 + len(patterns)
                outputs = self.count * (2 if mode == "transfer" else 1)
            self.policy = nn.Linear(width, outputs, bias=False)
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
        return self.mode in {"strength", "response", "blend"} | TRANSFER

    def explore(self, prediction, draw):
        if not self.count:
            return prediction + self.sigma * draw
        logits = prediction[..., : self.count]
        cdf = logits.softmax(-1).cumsum(-1)
        chosen = (draw[..., :1] >= cdf[..., :-1]).sum(-1, keepdim=True)
        token = torch.zeros_like(logits).scatter_(-1, chosen, 1.0)
        if self.mode == "transfer":
            token = torch.cat(
                (token, prediction[..., self.count :] + self.sigma * draw[..., 1:2]), -1
            )
        return token

    def selected(self, factors, token):
        """Only the feedback component changes. There is no motion playback."""
        bank = self.patterns.expand(*factors.shape[:-1], *self.patterns.shape)
        directions = torch.cat([factors.unsqueeze(-2), bank], -2)
        idx = token[..., : self.count].argmax(-1, keepdim=True)
        result = directions.gather(
            -2, idx[..., None].expand_as(factors.unsqueeze(-2))
        ).squeeze(-2)
        if self.mode == "transfer":
            residual = token[..., self.count :].gather(-1, idx)
            result = result + residual * (result - factors)
        return result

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
            if self.local:
                # Continuous anatomy features, not an ID of a known stance.
                features = torch.cat((features, latent[..., : -self.modes]), -1)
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
            if self.count:
                return self.student.respond(
                    h, error, base, self.selected(factors, choice)
                )[0]
            if self.mode == "strength":
                strength = choice.sum(-1, keepdim=True) / self.modes**0.5
                return (u + strength * (u - base)).clamp(0.0, 1.0)
            if self.mode == "blend":
                choice = choice.sum(-1, keepdim=True) / self.modes**0.5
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
                "local": self.local,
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
            student,
            local=record.get("local", False),
            patterns=sd.get("patterns"),
            **{k: record[k] for k in ("mode", "sigma", "interval", "scale")},
        )
        actor.load_state_dict(sd)
        return actor, record["meta"]


def paired_returns(values):
    """Center two returns from the same start and motor error stream."""
    if values.ndim != 1 or len(values) % 2:
        raise ValueError("Paired comparisons need two equal groups")
    a, b = values.chunk(2)
    return torch.cat((a - b, b - a)) * 0.5


def option_statistics(net, current, old, actions):
    """Log ratio of the executed option and KL(old || current) of the full law."""
    k = net.count
    logp = old[..., :k].log_softmax(-1)
    change = current[..., :k].log_softmax(-1) - logp
    divergence = -change
    if net.mode == "transfer":
        delta = (current[..., k:] - old[..., k:]) / net.sigma
        epsilon = (actions[..., k:] - old[..., k:]) / net.sigma
        drift = 0.5 * delta.square()
        change = change + delta * epsilon - drift
        divergence = divergence + drift
    return (change * actions[..., :k]).sum(-1), (logp.exp() * divergence).sum(-1)


def projected_update(net, obs, actions, returns):
    """Clipped PPO with an empirical feature-space preconditioner.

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
        actions = actions.double()
        eps = (actions - old) / net.sigma
    for _ in range(4):
        current = net.policy(obs).double()
        if net.count:
            change, _ = option_statistics(net, current, old, actions)
        else:
            delta = (current - old) / net.sigma
            change = (delta * eps - 0.5 * delta.square()).sum(-1)
        ratio = change.clamp(-18, 18).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        grad = torch.autograd.grad(loss, parameter)[0]
        with torch.no_grad():
            natural = (grad.double() @ design_inverse) @ design_inverse.T * len(obs)
            if net.count:
                # Initial categorical Fisher on the zero-mean logit span.
                natural *= net.count
                natural[net.count :] *= net.sigma**2
                step = parameter.double() - initial - 0.18 * natural
                for _ in range(12):
                    _, distance = option_statistics(
                        net, old + design @ step.T, old, actions
                    )
                    if distance.mean() <= 0.5 * 0.42**2:
                        break
                    step *= 0.5
            else:
                step = parameter.double() - initial - 0.18 * net.sigma**2 * natural
                rms = (design @ step.T / net.sigma).square().sum(-1).mean().sqrt()
                step /= torch.clamp_min(rms / 0.42, 1.0)
            parameter.copy_(initial + step)
    with torch.no_grad():
        if net.count:
            change, kl = option_statistics(net, net.policy(obs).double(), old, actions)
            if kl.mean() > 0.5 * 0.42**2 + 1e-5:
                raise ValueError("Exceeded the policy update budget")
        else:
            delta = (net.policy(obs).double() - old) / net.sigma
            kl = 0.5 * delta.square().sum(-1)
            change = (delta * eps).sum(-1) - kl
        ratio = change.clamp(-18, 18).exp()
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
def sample(
    world,
    net,
    meta,
    start,
    c,
    eps,
    noise,
    *,
    baseline=False,
    paired=False,
    profile=None,
    ticks=None,
):
    period, block = meta["period"], meta["block"]
    if ticks is not None and (profile is None or not 1 <= ticks <= period):
        raise ValueError("Short samples are only available in profiling mode")
    if profile is not None:
        profile.mark("reset")
    x = world.start(start)
    context = net.context(c)
    obs, actions, magnitudes, means, times, records = [], [], [], [], [], []
    memory = None
    for t in range(ticks or period):
        if t % block == 0:
            if profile is not None:
                profile.mark("network")
            signal = net.sense(x, context, memory)
            memory = signal[-1]
            if (t // block) % net.interval == 0:
                mean = net.policy(signal[0])
                token = net.explore(mean, eps[len(times)])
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
            if profile is not None:
                profile.mark("simulation")
        x, measurement = world.step((u + noise[t]).clamp(0.0, 1.0))
        records.append(measurement)
    if profile is not None:
        profile.mark("metrics")
    measures = torch.stack(records)
    if not torch.isfinite(measures).all():
        raise ValueError("Invalid physical measurement")
    if ticks is not None and ticks < period:
        return None, None, measures
    outcome = credit(measures, meta["goal"])
    starts = torch.as_tensor(times, device=x.device)[:, None]
    mask = starts <= outcome["valid"]
    active = (
        torch.arange(0, period, block, device=x.device)[:, None] <= outcome["valid"]
    )
    reward = outcome["score"].float() / 50.0
    if paired:
        reward = paired_returns(reward)
    if profile is not None:
        profile.mark("report")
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


def portable_model_digest(binary, paths):
    """Ignore only the installation directory of the final skybox texture.

    Relocating an identical runtime changes the absolute asset pathname in
    MuJoCo 3.16's MJB and the length of the path table. All compiled arrays,
    including the texture bytes and physical data, remain in the digest.
    Fall back to the original digest on an unrecognized layout.
    """
    suffix = b"/musclemimic_models/model/scene/musclemimic_skybox.png\0"
    if mj.__version__ != "3.16.0" or not paths.endswith(suffix):
        return hashlib.sha256(binary)
    raw = binary.tobytes()
    start = raw.find(paths)
    prefix = paths[: -len(suffix)].split(b"\0")[-1]
    size = np.int64(len(paths)).tobytes()
    index = raw.find(size, 0, 1024)
    if (
        not prefix.startswith(b"/")
        or start < 1024
        or index < 0
        or raw.count(size, 0, 1024) != 1
        or raw.find(paths, start + 1) != -1
    ):
        return hashlib.sha256(binary)
    end = start + len(paths) - len(suffix)
    digest = hashlib.sha256(b"relocated-skybox-v1\0")
    digest.update(raw[:index])
    digest.update(np.int64(len(paths) - len(prefix)).tobytes())
    digest.update(memoryview(raw)[index + len(size) : end - len(prefix)])
    digest.update(memoryview(raw)[end:])
    return digest


def reset_digest(m, web, widths, s, *, portable=False):
    """Bind the reset cache to exactly this model, reference and offline solver."""
    import clarabel
    import scipy

    binary = np.empty(mj.mj_sizeModel(m), np.uint8)
    mj.mj_saveModel(m, None, binary)
    digest = (
        portable_model_digest(binary, m.paths) if portable else hashlib.sha256(binary)
    )
    deps = [mj, np, scipy, clarabel]
    key = [list(widths), list(s.values()), [lib.__version__ for lib in deps]]
    digest.update(json.dumps(key).encode())
    for name in ("physics", "subjects", "demonstrations"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    for name in ("web-40.npz", "web-60.npz"):
        digest.update((web / name).read_bytes())
    return digest.hexdigest()


def load_starts(m, web, widths, s, device, dtype, cache=None):
    path = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (reset_digest(m, web, widths, s, portable=True) + ".npz")
        source = (
            path
            if path.is_file()
            else cache / (reset_digest(m, web, widths, s) + ".npz")
        )
    if path is not None and source.is_file():
        with np.load(source, allow_pickle=False) as data:
            states = data["initial"]
            if hashlib.sha256(states.tobytes()).hexdigest() != str(data["digest"]):
                raise ValueError("Corrupt standing poses")
    else:
        states = np.stack([stand_state(m, standing(m, web, w)) for w in widths])
    if (
        states.shape != (len(widths), m.nq + m.nv + m.na)
        or states.dtype != np.float64
        or not np.isfinite(states).all()
        or np.any(states[:, m.nq : m.nq + m.nv])
        or np.any((states[:, -m.na :] < 0) | (states[:, -m.na :] > 1))
    ):
        raise ValueError("Invalid free-standing reset")
    initial = torch.as_tensor(states)
    condition = torch.as_tensor(
        np.stack([measurements(m, row.numpy()) for row in initial])
    )
    for w, actual in zip(widths, condition[:, 0], strict=True):
        if abs(w - actual.item() * 1000) > 0.5:
            raise ValueError("Wrong heel distance")
    if path is not None and not path.exists():
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            np.savez(
                tmp, initial=states, digest=hashlib.sha256(states.tobytes()).hexdigest()
            )
        Path(tmp.name).replace(path)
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
    if net.count:
        # Keep the main stream aligned with the matched continuous arms.
        # Independent choices within a pair avoid a policy-dependent baseline.
        if extra is None:
            raise ValueError("Missing categorical exploration generator")
        shape = (n, 2 * pairs, 1)
        eps = torch.cat(
            [
                torch.rand(shape, generator=extra, device=x.device),
                torch.randn(shape, generator=extra, device=x.device),
            ],
            -1,
        )
    else:
        eps = torch.cat([eps, -eps], dim=1)
    return x[order], c[order], eps, noise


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


def pack_pairs(groups):
    """Stack the first half of every pair, then the corresponding second half."""
    if not groups or any(len(batch[0]) % 2 for batch in groups):
        raise ValueError("Expected complete pairs per subject")

    def merge(arrays, dim):
        first, second = zip(*(a.chunk(2, dim=dim) for a in arrays), strict=True)
        return torch.cat(first + second, dim=dim)

    return tuple(
        merge(data, d)
        for data, d in zip(zip(*groups, strict=True), (0, 0, 1, 1), strict=True)
    )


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
    local=False,
    verify_seeds=None,
    pack=False,
    start_cache=None,
    dynamics_only=False,
):
    if dynamics_only and not pack:
        raise ValueError("Use --pack for the dynamics-only Warp schedule")
    if (
        min(threads, pairs, updates) < 1
        or not 0 <= low <= high <= 1
        or updates * pairs < len(widths or [])
    ):
        raise ValueError("Invalid sampling or insufficient budget for all conditions")
    if verify_seeds is not None and (
        len(set(verify_seeds)) != len(verify_seeds) or any(k <= 0 for k in verify_seeds)
    ):
        raise ValueError("Verification seeds must be unique positive integers")
    torch.manual_seed(seed)
    student, meta = FamilyMotor.load(weights)
    plan = subject_groups(meta["conditions"], widths, shape, pairs, all_subjects)
    patterns = None
    if mode in TRANSFER:
        if not all_subjects or not meta.get("probes") or redraw:
            raise ValueError(
                "Feedback transfer requires all subjects and their measured responses"
            )
        patterns = torch.zeros(
            (len(meta["probes"]) + 1, student.response_context.shape[1])
        )
    actor = FamilyActor(
        student, mode, sigma, interval, scale, local=local, patterns=patterns
    )
    if redraw and not actor.episodic:
        raise ValueError("Redraw ablation requires a contextual policy")
    if actor.episodic and not redraw:
        actor.interval = interval = (meta["period"] + meta["block"] - 1) // meta[
            "block"
        ]
    if device == "native":
        if pack:
            raise ValueError("Packed subject arrays require MuJoCo Warp")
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
        "pack": pack,
        "dynamics_only": dynamics_only,
        "redraw": redraw,
        "local": local,
        "verify_seeds": verify_seeds,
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
        response_vectors = {}
        models = [build(s) for s, _, _ in plan]
        if pack:
            from warp_batch import WarpWorld

            half = [i for i, (_, _, n) in enumerate(plan) for _ in range(n)]
            world = WarpWorld(
                models[0],
                2 * pairs,
                device,
                subjects=(models, half * 2),
                dynamics_only=dynamics_only,
            )
            closing.callback(world.close)
            setting["packed_fields"] = world.changed_fields
        for m, (s, ww, n) in zip(models, plan, strict=True):
            if not pack:
                world = backend(m, 2 * n, threads, device)
                closing.callback(world.close)
            actor = actor.to(world.device)
            x, c = load_starts(m, web, ww, s, world.device, world.dtype, start_cache)
            with torch.no_grad():
                context = actor.context(c)
                if actor.count:
                    for i, w in enumerate(ww):
                        response_vectors[key(w, s)] = context[0][i, -actor.modes :]
                signal = actor.sense(x, context)
                first = actor.decode(signal, actor.policy(signal[0]))
                if not torch.equal(first, actor.student(x, context[0])[0]):
                    raise ValueError("Zero actor changes the original excitation")
            groups.append((world, x, c, n))
        if actor.count:
            keys = [meta["conditions"][i] for i in sorted(map(int, meta["probes"]))]
            actor.patterns[1:].copy_(torch.stack([response_vectors[k] for k in keys]))
            setting["patterns"] = keys
        out.mkdir(exist_ok=False, parents=True)
        store(out / "config.json", setting)
        print("started", setting, flush=True)
        actor.save(out / "zero.pt", meta)
        fit(actor, groups, meta, setting, out)
    if verify_seeds is not None:
        rows = compare(
            weights,
            web,
            out / "review.csv",
            [out / "policy.pt"],
            widths=widths,
            shape=shape,
            seeds=verify_seeds,
        )
        store(out / "review.json", paired_summary(rows))


def paired_summary(rows):
    """Count matched gains and losses separately from clean-trial retention."""
    result = {}
    for scope, noise in (("clean", False), ("perturbed", True)):
        subset = [
            r
            for r in rows
            if r["policy"] != "student" and bool(r["noise_seed"]) == noise
        ]
        if subset:
            result[scope] = {
                "trials": len(subset),
                "student": sum(r["success"] - r["delta"] for r in subset),
                "ppo": sum(r["success"] for r in subset),
                "gains": sum(r["delta"] > 0 for r in subset),
                "losses": sum(r["delta"] < 0 for r in subset),
            }
    return result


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
        if settings["redraw"] or actor.count
        else None
    )
    start = time.monotonic()
    curve = []
    with (out / "learning.jsonl").open("w") as log:
        for i in range(settings["updates"]):
            t0 = time.monotonic()
            batches = []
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
                batches.append(batch)
            if settings["pack"]:
                inputs = [(groups[0][0], pack_pairs(batches))]
            else:
                inputs = [(g[0], b) for g, b in zip(groups, batches, strict=True)]
            results = [
                sample(w, actor, meta, *b, paired=settings["paired"]) for w, b in inputs
            ]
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
            if actor.count:
                row["option_by_lane"] = (
                    training[1][:, : actor.count].argmax(-1).tolist()
                )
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
        "--mode",
        choices=MODES,
        required=True,
    )
    p.add_argument("--paired", action="store_true")
    p.add_argument("--start-cache", type=Path)
    p.add_argument("--dynamics-only", action="store_true")
    p.add_argument(
        "--pack",
        action="store_true",
        help="Batch differing anatomies into one Warp launch",
    )
    p.add_argument(
        "--verify-seeds",
        nargs="*",
        type=int,
        help="After training, compare the final policy with its Student from standing",
    )
    p.add_argument(
        "--local", action="store_true", help="Include the frozen continuous body code"
    )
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
