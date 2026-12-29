"""Latent exploration for per-actuator features with optional learned scales."""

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


def _scaled(x, logs, branch):
    # Scale columns and independent actuator residuals *separately*. Recomputing
    # the residual from the learned columns would pin the total variance.
    if logs is None or branch not in logs:
        return x
    log = logs[branch]
    if log.shape != x.shape[-1:]:
        raise ValueError(f"Invalid {branch} exploration width")
    return x * log.exp()


def draw(mean, std, rows, white, latent, share, *, logs=None):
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
    shared = (rows @ _scaled(latent, logs, "latent").unsqueeze(-1)).squeeze(-1)
    residual = _residual(rows, share) * _scaled(white, logs, "action")
    return mean + std * (math.sqrt(share) * shared + residual)


class Replay(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor
    rows: torch.Tensor


@dataclass(frozen=True)
class Lattice:
    """Correlated exploration for a shared muscle readout.

    Each rollout starts a new block. A latent vector is shared across muscles
    in one lane and held for 'period' decisions. Residuals are always fresh.
    'share' sets the initial variance split. With learned log scales, the two
    branches can then grow or shrink independently of one another.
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

    @staticmethod
    def snapshot(policy):
        """Keep the behavior scales immutable across PPO epochs and backtracks."""
        logs = policy.lattice_log
        if logs is not None:
            return {k: p.detach().clone() for k, p in logs.items()}

    def step(self, policy, state, context, memory, white, latent, *, heads=None):
        values, frames, peak = policy.actor._online(
            state, context, memory, policy.heads_with_motor if heads is None else heads
        )
        mean, std, value, motor = values
        rows = self.rows(motor)
        raw = draw(mean, std, rows, white, latent, self.share, logs=policy.lattice_log)
        history = BodyHistory(frames, raw.clamp(0, 1).detach(), peak)
        return PolicyOutput(mean, std, value), raw, history, rows

    def replay(self, policy, state, context, issued, *, live=None):
        mean, std, value, motor = policy.actor._replay(
            state, context, issued, 0, len(state), policy.heads_with_motor, live=live
        )
        return Replay(mean, std, value, self.rows(motor))

    def components(self, sd, basis, logs):
        """Low-rank factor and independent variance before action clipping."""
        factor = math.sqrt(self.share) * sd.unsqueeze(-1) * basis
        residual = sd * _residual(basis, self.share)
        return _scaled(factor, logs, "latent"), _scaled(
            residual, logs, "action"
        ).square()

    @torch.no_grad()
    def variance_share(self, sd, basis, logs):
        """Fraction of pre-clip marginal variance shared across live samples."""
        factor, diagonal = self.components(sd.double(), basis.double(), logs)
        shared = factor.square().sum()
        return (shared / (shared + diagonal.sum())).item()

    def law(self, mean, std, rows, raw, live, *, logs=None):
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
        factor, diagonal = self.components(sd, basis, logs)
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
