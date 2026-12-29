"""Output-matrix Lattice for a direct-control expert, in excitation coordinates."""

from math import log, pi

import torch
from torch.nn import functional as F

from motionlab.models.body_window import BodyHistory
from motionlab.models.dense_expert import DenseOutput


def components(actor, dtype=None):
    """Noise in the linear [-1,1] action convention maps to half amplitude."""
    w = actor.action_weight
    if dtype:
        w = w.to(dtype=dtype)
    logs = actor.noise_logs
    shared = w * (logs["latent"].to(w).exp() * 0.5)
    independent = logs["action"].to(w).exp() * 0.5
    return shared, independent


def law(actor):
    """One factor per policy, independent of state and broadcast over samples."""
    shared, independent = components(actor, torch.float64)
    shared_var = shared.square().sum()
    diag = independent.square()
    L = torch.linalg.cholesky(shared @ shared.T + diag.diag())
    return L, (shared_var / (shared_var + diag.sum())).detach().item()


def log_probability(factor, mean, draw):
    """Density of the unbounded Gaussian. Never score the clipped commands."""
    if (
        mean.ndim != 2
        or draw.shape != mean.shape
        or factor.shape != (mean.size(1), mean.size(1))
    ):
        raise ValueError("Invalid draw or Lattice dimensions")
    whitened = torch.linalg.solve_triangular(
        factor, (draw.double() - mean.double()).T, upper=False
    )
    return (
        -(whitened.square().sum(0) + mean.size(1) * log(2 * pi)) * 0.5
        - factor.diagonal().log().sum()
    )


@torch.no_grad()
def joint_kl(old, mean, new, proposal):
    """KL(old || new) in joint action space, averaged over real decisions."""
    matrix = torch.linalg.solve_triangular(new, old, upper=False)
    residual = torch.linalg.solve_triangular(
        new, (mean.double() - proposal.double()).T, upper=False
    )
    logdet = new.diagonal().log().sum() - old.diagonal().log().sum()
    return float(
        logdet
        + 0.5 * (matrix.square().sum() - len(new) + residual.square().sum(0).mean())
    )


class OutputLattice:
    period = 1

    @staticmethod
    @torch.no_grad()
    def initialize(actor, *, rms=None, fraction=None):
        """Repartition the *actual* output variance once, on fresh policies only.

        The actor output matrix can have very small row norms. Equal latent and
        motor log stds therefore do not give equal shared and independent power.
        Both sets of scales remain trainable. The likelihood uses these same logs.
        """
        if rms is None and fraction is None:
            return
        shared, independent = components(actor, torch.float64)
        powers = torch.stack((shared.square().sum(), independent.square().sum()))
        if not torch.isfinite(powers).all() or powers.min() <= 0:
            raise ValueError("Need both sources of output noise")
        total = powers.sum() if rms is None else actor.muscles * rms**2
        share = powers[0] / powers.sum() if fraction is None else fraction
        if not 0 < share < 1 or (rms is not None and not 0 < rms < float("inf")):
            raise ValueError("Expected an interior Lattice split and positive RMS")
        for key, target, start in zip(
            ("latent", "action"),
            (share * total, (1 - share) * total),
            powers,
            strict=True,
        ):
            actor.noise_logs[key].add_(0.5 * torch.log(target / start))

    @staticmethod
    def snapshot(policy):
        return {k: v.detach().clone() for k, v in policy.lattice_log.items()}

    @staticmethod
    def step(policy, state, context, memory, white, latent, *, heads=None):
        heads = policy.heads_with_motor if heads is None else heads
        (mean, std, value, empty), frames, peak = policy.actor._online(
            state, context, memory, heads
        )
        shared, independent = components(policy.actor)
        if white.shape != mean.shape or latent.shape != (len(mean), shared.size(1)):
            raise ValueError(
                "Action and latent draws must be independent vectors per lane"
            )
        raw = mean + white * independent + F.linear(latent, shared)
        memory = BodyHistory(frames, raw.clamp(0, 1).detach(), peak)
        return DenseOutput(mean, std, value), raw, memory, empty
