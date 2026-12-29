"""Fixed-decision PPO batches made of independent, causal rollout prefixes."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch.nn import functional as F


@dataclass
class WindowBatch:
    frames: torch.Tensor
    condition: torch.Tensor
    samples: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    basis: torch.Tensor
    returns: torch.Tensor
    advantage: torch.Tensor
    reward: torch.Tensor


@torch.no_grad()
def prepare(policy, sequence, **discount):
    """Compute GAE *before* joining fragments; construct windows before packing."""
    b = sequence
    if not b.lattice or b.lattice.period != 1 or b.lattice_log is None:
        raise ValueError("Independent Lattice draws with learned scales are required")
    if (
        policy.lattice_log is None
        or set(policy.lattice_log) != set(b.lattice_log)
        or any(
            not torch.equal(policy.lattice_log[k], v) for k, v in b.lattice_log.items()
        )
    ):
        raise ValueError("Inconsistent behavior scales")
    live, target, adv = b.returns(**discount)
    frames, attrs = policy.actor._replay(
        b.state, b.context, b.issued, 0, len(b.state), lambda x, c: (x, c), live=live
    )
    return WindowBatch(
        frames[live],
        attrs[live],
        b.raw[live],
        b.mean[live],
        b.std[live],
        b.rows[live],
        target,
        adv,
        b.reward[live],
    )


def _law(lattice, mean, std, basis, b, scales):
    # period=1 only: every packed window has a fresh latent draw.
    live = torch.ones((1, len(mean)), dtype=torch.bool)
    return lattice.law(
        mean[None], std[None], basis[None], b.samples[None], live, logs=scales
    )


def _share(law):
    return float(law.cov_factor.square().sum()), float(law.cov_diag.sum())


@torch.no_grad()
def _blocks(parts, tile, lattice, prior):
    fields = tuple(WindowBatch.__dataclass_fields__)
    # Consume originals as each field is joined so there is no second full
    # copy of the large action-space bases during backpropagation.
    chunks = {}
    for name in fields:
        merged = torch.cat([getattr(b, name) for b in parts])
        if name == "advantage":
            merged = (merged - merged.mean()) / merged.std(unbiased=False).clamp_min(
                1e-8
            )
        chunks[name] = merged.split(tile)
    parts.clear()
    blocks = []
    for values in zip(*chunks.values(), strict=True):
        b = WindowBatch(*values)
        old = _law(lattice, b.mean, b.std, b.basis, b, prior)
        old_lp = old.log_prob(b.samples.double())
        b.basis = None
        blocks.append((b, old, old_lp))
    return blocks


def update(ppo, parts, execution, lattice, epochs):
    """Consume one population; one aggregate gradient and one KL gate per epoch."""
    if (
        not parts
        or epochs < 1
        or lattice.period != 1
        or ppo.policy is not execution.master
    ):
        raise ValueError("Expected one on-policy population with fresh latent draws")
    n = sum(len(b.samples) for b in parts)
    logs = ppo.policy.lattice_log
    prior = lattice.snapshot(ppo.policy)
    blocks = _blocks(parts, execution.tile, lattice, prior)
    shared, independent = map(
        sum, zip(*(_share(prev) for _, prev, _ in blocks), strict=True)
    )
    before_share = shared / (shared + independent)
    stats = {}
    proposed = {}

    def forward(b):
        mean, std, value, motor = execution(b.frames, b.condition)
        dist = _law(lattice, mean, std, lattice.rows(motor), b, logs)
        return dist, value

    def ratios(dist, b, old_lp):
        return (dist.log_prob(b.samples.double()) - old_lp).exp()

    def measure():
        execution.sync()
        total, value_loss, clipped, share, diag = 0.0, 0.0, 0, 0.0, 0.0
        for b, prev, old_lp in blocks:
            dist, value = forward(b)
            total += torch.distributions.kl_divergence(prev, dist).sum().item()
            # Each exact KL is non-negative. Early rejection is permitted,
            # acceptance always needs every window of every fragment.
            if (
                not isfinite(total)
                or total > n * ppo.max_kl
                or not torch.isfinite(value).all()
            ):
                return float("inf")
            value_loss += F.smooth_l1_loss(value, b.returns, reduction="sum").item()
            clipped += int(((ratios(dist, b, old_lp) - 1).abs() > 0.2).sum())
            a, d = _share(dist)
            share += a
            diag += d
        proposed.update(
            value_after=value_loss / n,
            clip_fraction=clipped / n,
            lattice_share_after=share / (share + diag),
        )
        return total / n

    accepted = []
    replay_error = value_before = joint = 0.0
    for epoch in range(epochs):
        ppo.opt.zero_grad(set_to_none=True)
        execution.zero()
        for b, _, old_lp in blocks:
            dist, value = forward(b)
            r = ratios(dist, b, old_lp)
            obj, critic, _ = ppo.loss(r, b.advantage, value, b.returns)
            weight = len(r) / n
            if not epoch:
                error = (r.detach() - 1).abs().max().item()
                if not isfinite(error) or error > 0.005:
                    raise ValueError(f"On-policy replay drift {error}")
                replay_error = max(replay_error, error)
                value_before += critic.item() * weight
            (obj * weight).backward()
        execution.merge()
        candidate = ppo.guarded_step(measure)
        if candidate is None:
            execution.sync()
            break
        joint, scale = candidate
        accepted.append(scale)
        stats.update(proposed)

    result = dict(
        accepted=len(accepted),
        scales=accepted,
        epochs=epochs,
        replay_error=replay_error,
        joint_kl=joint,
        decisions=n,
        value_before=value_before,
        value_after=value_before,
        clip_fraction=0.0,
        lattice_share_before=before_share,
        lattice_share_after=before_share,
        mean_reward=sum(float(b.reward.sum()) for b, _, _ in blocks) / n,
    )
    result.update(stats)
    for key, p in logs.items():
        diff = (p.detach() - prior[key]).abs()
        result[f"lattice_{key}_updated"] = int(diff.count_nonzero())
        result[f"lattice_{key}_max_delta"] = diff.max().item()
    return result
