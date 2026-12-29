"""KINESIS-style direct-control expert on MotionLab's causal observation window.

This variant has no Transformer weights or learned input shortcuts. The actor and
value MLPs are disjoint. The policy statistics are buffers, not model parameters.
"""

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import torch
from torch import nn

from motionlab.body.token_layout import CONDITIONS, BodyLayout
from motionlab.models.body_window import WINDOW, BodyHistory, BodyWindow

UNITS = (2048, 1536, 1024, 1024, 512, 512)


class DenseOutput(NamedTuple):
    """The standard deviation is marginal only. PPO uses the full covariance."""

    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor


@dataclass(frozen=True)
class Channels:
    sensors: int
    j: int
    conditions: int = len(CONDITIONS)
    rich: bool = False


def mlp(inputs, widths, outputs):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(inputs, width), nn.SiLU()])
        inputs = width
    head = nn.Linear(inputs, outputs)
    with torch.no_grad():
        head.weight.mul_(0.1)
        head.bias.zero_()
    return nn.Sequential(*layers, head)


class RunningInputs(nn.Module):
    """Merge population moments during actor optimization only."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.zeros(width))
        self.register_buffer("std", torch.zeros(width))

    @torch.no_grad()
    def observe(self, x):
        if x.ndim != 2 or not len(x) or x.shape[1:] != self.mean.shape:
            raise ValueError("Require a nonempty matrix of valid policy inputs")
        variance, mean = torch.var_mean(x, dim=0, unbiased=False)
        w = self.count.to(x) / (len(x) + self.count).to(x)
        self.variance.copy_(
            w * self.variance
            + (1 - w) * variance
            + w * (1 - w) * (mean - self.mean).square()
        )
        self.mean.copy_(w * self.mean + (1 - w) * mean)
        self.std.copy_(self.variance.sqrt())
        self.count.add_(len(x))

    def forward(self, x):
        if not self.count.item():
            return x
        return ((x - self.mean) / (self.std + 1e-8)).clamp(-5, 5)


def flatten(frames, condition):
    """Chronological sensor, issued-action and validity history, then the current goal."""
    return torch.cat((frames.flatten(1), condition), dim=-1)


class DenseActor(BodyWindow):
    def __init__(
        self,
        layout,
        *,
        target_shape,
        max_frames=40,
        widths=UNITS,
        body_center=None,
        body_scale=None,
    ):
        super().__init__()
        if not widths or min(*widths, *target_shape, max_frames) < 1:
            raise ValueError("Invalid layer or input shape")
        self.layout = layout
        self.config = {
            "target_shape": tuple(target_shape),
            "use_action": True,
            "max_frames": max_frames,
        }
        self.widths = tuple(widths)
        self.muscles = len(layout.muscles)
        self.memory_size = widths[-1]
        self.tokens = Channels(len(layout.indices), len(layout.joints))
        self.history_stride = 1
        self._register_inputs(layout, None, None, body_center, body_scale)
        self.inputs = (
            WINDOW * (self.tokens.sensors + self.muscles + 4)
            + self.tokens.conditions
            + prod(target_shape)
        )
        self.norm = RunningInputs(self.inputs)
        self.net = mlp(self.inputs, widths, self.muscles)
        self.log_std = nn.Parameter(torch.zeros(self.muscles + self.memory_size))
        # Optional training-only snapshot. None leaves legacy state dicts untouched.
        self.register_buffer("exploration_basis", None)

    @property
    def action_weight(self):
        return self.net[-1].weight

    @property
    def noise_weight(self):
        return (
            self.action_weight
            if self.exploration_basis is None
            else self.exploration_basis
        )

    def fix_exploration_basis(self):
        """Keep the initial projection for noise only. Never recapture it on resume."""
        if self.exploration_basis is not None:
            raise ValueError("Exploration projection already captured")
        self.exploration_basis = self.action_weight.detach().clone()

    @property
    def noise_logs(self):
        act, latent = self.log_std.split((self.muscles, self.memory_size))
        return {"action": act, "latent": latent}

    def unbounded(self, x):
        # Store means and draws in excitation coordinates, *before* clipping.
        return (self.net(self.norm(x)) + 1) * 0.5

    def _mean(self, frames, condition):
        return (self.unbounded(flatten(frames, condition)),)

    def advance(self, state, ctx, memory=None):
        (raw,), frames, peak = self._online(state, ctx, memory, self._mean)
        issued = raw.clamp(0, 1)
        return raw, issued, BodyHistory(frames, issued.detach(), peak), None

    def forward(self, state, context, memory=None):
        _, issued, cache, _ = self.advance(state, context, memory)
        return issued, cache


class DenseExpert(nn.Module):
    architecture = "tracking-mlp-lattice-v1"
    lattice_learn = "both"
    # The Lattice basis is the common output matrix. Never replicate it per decision.
    motor_shape = (0,)

    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.critic = mlp(actor.inputs, actor.widths, 1)

    @property
    def lattice_log(self):
        return self.actor.noise_logs

    def heads_with_motor(self, frames, condition):
        x = flatten(frames, condition)
        mean = self.actor.unbounded(x)
        return (
            mean,
            self.marginal_std().expand_as(mean),
            self.critic(x).squeeze(-1),
            x.new_empty((len(x), 0)),
        )

    def marginal_std(self):
        logs = self.lattice_log
        weight = self.actor.noise_weight * logs["latent"].exp()
        return 0.5 * (weight.square().sum(1) + (2 * logs["action"]).exp()).sqrt()

    def advance(self, state, context, memory=None, *, white=None):
        if white is not None:
            raise ValueError("Sample with the full output-matrix noise law")
        (mean, std, value, _), frames, peak = self.actor._online(
            state, context, memory, self.heads_with_motor
        )
        issued = mean.clamp(0, 1)
        return (
            DenseOutput(mean, std, value),
            mean,
            BodyHistory(frames, issued.detach(), peak),
        )

    def record(self):
        return {
            "architecture": self.architecture,
            "layout": self.actor.layout.record(),
            "widths": self.actor.widths,
            "target_shape": self.actor.config["target_shape"],
            "max_frames": self.actor.config["max_frames"],
            "state": self.state_dict(),
        }

    @classmethod
    def restore(cls, record):
        if record["architecture"] != cls.architecture:
            raise ValueError("Wrong dense expert version")
        with torch.random.fork_rng(devices=[]):
            policy = cls(
                DenseActor(
                    BodyLayout(**record["layout"]),
                    widths=record["widths"],
                    target_shape=record["target_shape"],
                    max_frames=record["max_frames"],
                )
            )
        if not torch.equal(policy.actor.index, record["state"]["actor.index"].cpu()):
            raise ValueError("Inconsistent anatomical channel indices")
        if "actor.exploration_basis" in record["state"]:
            basis = record["state"]["actor.exploration_basis"]
            if (
                basis.shape != policy.actor.action_weight.shape
                or basis.dtype != policy.actor.action_weight.dtype
                or not torch.isfinite(basis).all()
            ):
                raise ValueError("Invalid stored Lattice projection")
            policy.actor.exploration_basis = torch.empty_like(
                policy.actor.action_weight
            )
        policy.load_state_dict(record["state"], strict=True)
        return policy
