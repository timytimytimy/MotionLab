"""Family utilities shared by archived studies."""

import torch

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape
from motionlab.tasks.squat import credit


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
