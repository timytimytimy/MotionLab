"""Next-pose objective independent of actor internals and physics implementation."""

from typing import NamedTuple
import torch
import numpy as np

# Eight anatomical goals, COM/spine and measured ground contact.
TARGET_SHAPE = (10, 12)
PHASES = ("standing", "descent", "braking", "bottom", "ascent")


class Sample(NamedTuple):
    points: torch.Tensor
    velocity: torch.Tensor
    com: torch.Tensor
    lumbar: torch.Tensor
    peak: torch.Tensor


def lumbar_vector(current, initial):
    """Log rotation of the actual lumbar chain in the pelvis frame (radians)."""
    r = current @ initial.transpose(-1, -2)
    diff = 0.5 * (r - r.transpose(-1, -2))
    axis = torch.stack([diff[..., 2, 1], diff[..., 0, 2], diff[..., 1, 0]], -1)
    sine = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    cosine = 0.5 * (r.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1)
    return axis * (torch.atan2(sine, cosine) / sine.clamp_min(1e-12))


def observe(body, origin, neutral, peak):
    drop = origin[:, 2] - body.com[:, 2]
    return Sample(
        body.points,
        body.velocity,
        body.com,
        lumbar_vector(body.relative, neutral),
        torch.maximum(peak, drop),
    )


def features(actual, goal, origin, drift, loads, weight):
    """Only t+1 reference, physical t, recorded foot loads and standing calibration."""
    contact = torch.cat(
        (drift.flatten(1) / 0.03, loads / weight[:, None], (loads > 0).to(loads)), -1
    )
    if goal is None:
        # Preserve actual contact feedback without reading any reference frame.
        return torch.cat(
            (
                contact.new_zeros(len(contact), TARGET_SHAPE[0] - 1, TARGET_SHAPE[1]),
                contact[:, None],
            ),
            1,
        )
    markers = torch.cat(
        (
            (goal.points - origin[:, None]),
            (goal.points - actual.points) / 0.08,
            goal.velocity,
            (goal.velocity - actual.velocity) / 0.4,
        ),
        dim=-1,
    )
    trunk = torch.cat(
        (
            goal.com - origin,
            (goal.com - actual.com) / 0.04,
            goal.lumbar / 0.1,
            (goal.lumbar - actual.lumbar) / 0.1,
        ),
        dim=-1,
    )
    return torch.cat((markers, trunk[:, None], contact[:, None]), dim=1)


class Match(NamedTuple):
    quality: torch.Tensor
    motion: torch.Tensor
    reward: torch.Tensor


def compare(before, after, prior, goal):
    """Score the same t+1 target the actor saw. Avoid rewarding stationary limbs.

    Scale-free alignment of displacement across all landmarks is 1 on a match,
    0 at rest and negative for reversal. At rest targets also require the
    correct peak so waiting for a clip to end cannot earn a return-to-stand.
    """

    def error(a, b, scale):
        return ((a - b) / scale).square().sum(-1)

    quality = torch.exp(
        -(
            0.4 * error(after.points, goal.points, 0.08).mean(-1)
            + 0.2 * error(after.velocity, goal.velocity, 0.35).mean(-1)
            + 0.25 * error(after.com, goal.com, 0.05)
            + 0.15 * error(after.lumbar, goal.lumbar, 0.10)
        )
    )
    x = after.points - before.points
    y = goal.points - prior.points
    desired = y.square().sum((-2, -1))
    actual = x.square().sum((-2, -1))
    alignment = 2 * (x * y).sum((-2, -1)) / (desired + actual).clamp_min(1e-12)
    hold = torch.exp(-((after.peak - goal.peak) / 0.04).square() - actual / 0.01**2)
    motion = torch.where(desired > 1e-10, alignment, hold)
    reward = quality * motion.clamp_min(0) + motion.clamp_max(0) - 0.25 * (1 - quality)
    return Match(quality, motion, reward)


def transition(valid, failed, at_end, match):
    """Four physical ticks. Keep the decision that fails, never score its suffix."""
    if failed.shape != (4, len(valid)):
        raise ValueError("Expected four 10 ms ticks per decision")
    survived = (~failed).int().cumprod(0).bool().sum(0)
    duration = valid * ((survived + 1).clamp_max(4) * 0.25)
    hit = survived < 4
    terminal = valid & (hit | at_end)
    reward = torch.where(valid, torch.where(hit, -1.0, match.reward), 0.0)
    return reward, duration, terminal


class Targets:
    """Stage reference tensors once per rollout, on the simulation device."""

    def __init__(self, world, refs, starts, horizon):
        chosen = [refs[s.clip] for s in starts]

        def pack(values):
            return torch.as_tensor(
                np.stack(values), device=world.device, dtype=world.dtype
            )

        n = [r.steps - s.step for r, s in zip(chosen, starts, strict=True)]
        self.remaining = torch.tensor(n, device=world.device)
        self.horizon = min(horizon, max(n))
        if min(n) < 1 or self.horizon < 1 or len(starts) != world.lanes:
            raise ValueError("Need a valid start in every lane")
        self.initial = pack([s.state for s in starts])
        self.standing = pack([r.standing for r in chosen])
        self.condition = pack([r.condition for r in chosen])
        self.origin = pack([r.com[0] for r in chosen])
        self.neutral = pack([r.spine for r in chosen])
        self.feet = pack([r.feet for r in chosen])
        self.peak = pack([r.peak[s.step] for r, s in zip(chosen, starts, strict=True)])[
            :, None
        ]
        # Only a live truncation consumes the extra bootstrap goal.
        columns = []
        for r, s in zip(chosen, starts, strict=True):
            t = np.minimum(s.step + np.arange(self.horizon + 2), r.steps)
            peak = np.maximum.accumulate(r.com[0, 2] - r.com[:, 2])
            columns.append(
                Sample(r.points[t], r.velocity[t], r.com[t], r.lumbar[t], peak[t])
            )
        self.path = Sample(
            *(pack(parts).transpose(0, 1) for parts in zip(*columns, strict=True))
        )

    def at(self, index):
        return Sample(*(v[index] for v in self.path))

    def tokens(self, actual, body, step, weight, show_goal=True):
        return features(
            actual,
            self.at(step + 1) if show_goal else None,
            self.origin,
            body.drift,
            body.loads,
            weight,
        )
