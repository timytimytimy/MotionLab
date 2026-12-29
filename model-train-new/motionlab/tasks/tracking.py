"""Next-pose objective independent of actor internals and physics implementation."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

# Eight anatomical goals, COM/spine and measured ground contact.
TARGET_SHAPE = (10, 12)
PHASES = ("standing", "descent", "braking", "bottom", "ascent")


@dataclass(frozen=True)
class Clock:
    """A reference frame is 40 ms. A sensor tick is five 2 ms integrations."""

    control_ms: int = 40
    early_feedback: bool = False

    def __post_init__(self):
        if self.control_ms not in (10, 20, 40):
            raise ValueError("Expected a 10, 20 or 40 ms control interval")
        if self.control_ms != 40 and not self.early_feedback:
            raise ValueError("Faster decisions require --early-feedback")

    @property
    def ticks(self):
        return self.control_ms // 10

    @property
    def stride(self):
        return 40 // self.control_ms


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


def transition(valid, failed, at_end, match, *, clock=Clock()):
    """Score complete valid 10 ms intervals. Charge one failure and cut GAE."""
    if failed.shape != (clock.ticks, len(valid)):
        raise ValueError("Control and sensor clocks disagree")
    prefix = (~failed).int().cumprod(0).bool()
    survived = prefix.sum(0)
    # Durations for discount and budgets are always in units of 40 ms.
    duration = valid * ((survived + 1).clamp_max(clock.ticks) * 0.25)
    hit = survived < clock.ticks
    terminal = valid & (hit | at_end)
    if clock.early_feedback:
        if match.reward.shape != prefix.shape:
            raise ValueError("Need one tracking score per sensor tick and lane")
        reward = torch.where(prefix, match.reward, 0.0).sum(0) * 0.25 - hit.to(
            match.reward
        )
    else:
        reward = torch.where(hit, -1.0, match.reward)
    return torch.where(valid, reward, 0.0), duration, terminal


class Targets:
    """Stage reference tensors once per rollout, on the simulation device."""

    def __init__(self, world, refs, starts, horizon, *, clock=Clock(), subframes=False):
        self.clock = clock
        self.dense = clock.early_feedback or subframes
        chosen = [refs[s.clip] for s in starts]

        def pack(values):
            return torch.as_tensor(
                np.stack(values), device=world.device, dtype=world.dtype
            )

        n = [
            (r.steps - s.step) * clock.stride
            for r, s in zip(chosen, starts, strict=True)
        ]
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
            if self.dense:
                if r.feedback is None:
                    raise ValueError("Missing 10 ms reference measurements")
                # Hold look-ahead at 40 ms even when issuing more commands.
                length = self.horizon * clock.ticks + 5
                t = np.minimum(4 * s.step + np.arange(length), 4 * r.steps)
                columns.append(Sample(*(v[t] for v in r.feedback)))
                continue
            t = np.minimum(s.step + np.arange(self.horizon + 2), r.steps)
            peak = np.maximum.accumulate(r.com[0, 2] - r.com[:, 2])
            columns.append(
                Sample(r.points[t], r.velocity[t], r.com[t], r.lumbar[t], peak[t])
            )
        self.path = Sample(
            *(pack(parts).transpose(0, 1) for parts in zip(*columns, strict=True))
        )

    def at(self, index, offset=0):
        if self.dense:
            index = index * self.clock.ticks + offset
        elif offset:
            raise ValueError("Subframe lookups require 10 ms measurements")
        return Sample(*(v[index] for v in self.path))

    def at_stop(self, index, readings_failed):
        if not self.dense:
            raise ValueError("Stopping inside a decision needs 10 ms targets")
        valid = (~readings_failed).int().cumprod(0).sum(0)
        times = index * self.clock.ticks + (valid + 1).clamp_max(self.clock.ticks)
        lanes = torch.arange(len(times), device=times.device)
        return Sample(*(v[times, lanes] for v in self.path))

    def tokens(self, actual, body, step, weight, show_goal=True):
        return features(
            actual,
            self.at(step + self.clock.stride) if show_goal else None,
            self.origin,
            body.drift,
            body.loads,
            weight,
        )
