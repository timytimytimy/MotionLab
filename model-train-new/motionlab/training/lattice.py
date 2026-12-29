"""Latent exploration for per-actuator features. No new policy parameters."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.distributions import LowRankMultivariateNormal
from torch.nn import functional as F

from motionlab.models.body_transformer import BodyHistory, PolicyOutput


def feature_rows(motor):
    """One unit row per muscle. A missing feature gets independent noise only."""
    return F.normalize(motor, dim=-1)


def _residual(rows, share):
    # Normalize the diagonal even for a zero (or epsilon-sized) feature vector.
    return (1 - share * rows.square().sum(-1).clamp_max(1)).sqrt()


def draw(mean, std, rows, white, latent, share):
    """Sample before clipping. Only the latent draw can persist across steps."""
    if not 0 <= share < 1 or mean.shape != std.shape or mean.shape != white.shape:
        raise ValueError("Expected matching muscle tensors and 0 <= share < 1")
    if not share:
        return mean + std * white
    if (
        rows.shape[:-1] != mean.shape
        or latent.shape != mean.shape[:-1] + rows.shape[-1:]
    ):
        raise ValueError("Expected one shared latent vector per lane")
    shared = (rows @ latent.unsqueeze(-1)).squeeze(-1)
    return mean + std * (math.sqrt(share) * shared + _residual(rows, share) * white)


class Replay(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor
    rows: torch.Tensor


@dataclass(frozen=True)
class Lattice:
    """Fixed-variance-share correlated exploration for a shared muscle readout.

    Each rollout starts a new block. A latent vector is shared across muscles
    in one lane and held for 'period' decisions. Residuals are always fresh.
    The deterministic actor and its serialized parameters do not change.
    """

    share: float
    period: int = 1
    center: bool = False

    def __post_init__(self):
        if not 0 < self.share < 1 or type(self.period) is not int or self.period < 1:
            raise ValueError("Require 0 < share < 1 and a positive integer period")

    def rows(self, motor):
        if self.center:
            motor = motor - motor.mean(-2, keepdim=True)
        return feature_rows(motor)

    def step(self, policy, state, context, memory, white, latent):
        values, frames, peak = policy.actor._online(
            state, context, memory, policy.heads_with_motor
        )
        mean, std, value, motor = values
        rows = self.rows(motor)
        raw = draw(mean, std, rows, white, latent, self.share)
        history = BodyHistory(frames, raw.clamp(0, 1).detach(), peak)
        return PolicyOutput(mean, std, value), raw, history, rows

    def replay(self, policy, state, context, issued):
        mean, std, value, motor = policy.actor._replay(
            state, context, issued, 0, len(state), policy.heads_with_motor
        )
        return Replay(mean, std, value, self.rows(motor))

    def law(self, mean, std, rows, raw, live):
        """Exact marginal law given preceding *raw* draws in the same block.

        x_t = mean_t + F_t z + sqrt(D_t) e_t. Integrate the shared z out.
        For period > 1, update its Gaussian posterior from earlier draws only.
        Its precision is I + sum(F' D^-1 F), information sum(F' D^-1 (x-mean)).
        History fed to the actor uses clipped commands, never raw samples.
        """
        if (
            mean.shape != raw.shape
            or std.shape != raw.shape
            or mean.ndim != 3
            or live.shape != mean.shape[:2]
            or rows.shape[:-1] != mean.shape
        ):
            raise ValueError("Expected [time, lane, actuator] and per-actuator rows")
        # Use double precision for joint log ratios and KL over hundreds of axes.
        mu, sd, basis = mean[live].double(), std[live].double(), rows[live].double()
        factor = math.sqrt(self.share) * sd.unsqueeze(-1) * basis
        diagonal = (sd * _residual(basis, self.share)).square()
        if self.period > 1 and len(mean) > 1:
            # Rollouts have one contiguous valid prefix per lane. Scatter only
            # small sufficient statistics, never a [time, lane, 354, 354] matrix.
            k = factor.shape[-1]
            weighted = factor.transpose(-1, -2) / diagonal.unsqueeze(-2)
            obs = torch.cat((factor, (raw[live].double() - mu).unsqueeze(-1)), -1)
            stats = factor.new_zeros(*live.shape, k, k + 1)
            stats[live] = weighted @ obs
            prior = torch.cat(
                [
                    F.pad(block[:-1].cumsum(0), (0, 0, 0, 0, 0, 0, 1, 0))
                    for block in stats.split(self.period)
                ]
            )[live]
            precision = prior[..., :k] + torch.eye(k, device=mu.device, dtype=mu.dtype)
            chol = torch.linalg.cholesky(precision)
            post = torch.cholesky_solve(prior[..., k:], chol)
            mu = mu + (factor @ post).squeeze(-1)
            factor = torch.linalg.solve_triangular(
                chol, factor.transpose(-1, -2), upper=False
            ).transpose(-1, -2)
        return LowRankMultivariateNormal(mu, factor, diagonal, validate_args=False)
