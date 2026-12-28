"""Task-conditioned neural policy trained from scratch. No phase or teacher input."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from motionlab.body.physics import arms, basis, gains
from motionlab.data.web import HORIZONS, geom

WIDTH = 128
K = 81
N = 354
P = 34


def synergy(m, stand):
    # Used only to correlate exploration, not to constrain the action mean.
    d = geom(m, stand)
    jac = arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None]
    return torch.tensor(np.linalg.qr(jac)[0], dtype=torch.float32)


def mlp(n, h=WIDTH):
    return nn.Sequential(nn.Linear(n, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())


class GaussianPolicy(nn.Module):
    """Full-rank exploration on excitation commands, shared by both actors."""

    def sigmas(self):
        return self.log_std.clamp(-2, 1).exp() * self.q.new_tensor([0.0025, 0.015])

    def projection(self, x, frame):
        if frame is None:
            q = x @ self.q
            return q, q @ self.q.T
        q = torch.bmm(x[:, None, :], frame)
        return q[:, 0], torch.bmm(q, frame.transpose(1, 2))[:, 0]

    def sample(self, mu, generator, frame=None):
        e = torch.randn(mu.shape, generator=generator)
        _, proj = self.projection(e, frame)
        a, b = self.sigmas()
        return mu + a * (e - proj) + b * proj

    def energies(self, x, frame=None):
        q, proj = self.projection(x, frame)
        return torch.stack(((x - proj).square().sum(1), q.square().sum(1)), dim=-1)

    def stats(self, cmd, old, old_std, mu, frame=None):
        # Exact joint ratio for a full-rank Gaussian in two orthogonal subspaces.
        # The sampled action is stored before environmental clipping to [0,1].
        std = self.sigmas()
        dims = mu.new_tensor([N - self.q.shape[1], self.q.shape[1]])
        log_ratio = (
            self.energies(cmd - old, frame) / old_std.square()
            - self.energies(cmd - mu, frame) / std.square()
        ) * 0.5 + dims * (old_std / std).log()
        kl = 0.5 * (
            self.energies(mu - old, frame) / std.square()
            + dims * ((old_std / std).square() - 1 + 2 * (std / old_std).log())
        )
        entropy = (dims * (std.log() + 0.5 * math.log(2 * math.pi * math.e))).sum() / N
        return log_ratio.sum(1).clamp(-20, 20).exp(), kl.sum(1), entropy


class Agent(GaussianPolicy):
    def __init__(self, q):
        super().__init__()
        self.register_buffer("q", q)
        self.body = mlp(K)
        self.intent = nn.Linear(WIDTH, len(HORIZONS) * P)
        self.muscle = nn.Sequential(nn.Linear(2 * N + 15, 96), nn.SiLU())
        self.shared = mlp(WIDTH + 96 + len(HORIZONS) * P)
        self.action = nn.Linear(WIDTH, N)
        self.coordination = nn.Linear(WIDTH, q.shape[1])
        for head in (self.action, self.coordination):
            nn.init.normal_(head.weight, std=0.001)
            nn.init.zeros_(head.bias)
        self.log_std = nn.Parameter(torch.zeros(2))
        self.critic = nn.Sequential(nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 1))
        self.real = nn.Sequential(
            nn.Linear(WIDTH + N, 128),
            nn.SiLU(),
            nn.Linear(128, len(HORIZONS) * (P + 2)),
        )

    def desired(self, x):
        return self.intent(self.body(x)).reshape(-1, 3, P)

    def features(self, x):
        h = self.body(x[:, :K])
        return self.shared(torch.cat((h, self.intent(h), self.muscle(x[:, K:])), dim=1))

    def forward(self, x):
        z = self.features(x)
        # Center the excitation distribution at current activation. Both dense and
        # coordinated changes are learned. MuJoCo performs the activation update.
        mean = (
            x[:, K : K + N]
            + 0.03 * self.action(z)
            + 0.10 * self.coordination(z) @ self.q.T
        )
        return mean, self.critic(z).flatten(), z

    def realized(self, z, u):
        return self.real(torch.cat((z, u), dim=1)).reshape(-1, 3, P + 2)


def forecast_loss(pred, y, mask):
    err = F.smooth_l1_loss(
        pred[:, :, :P], y[:, :, :P], reduction="none", beta=0.25
    ).mean(2)
    touch = F.binary_cross_entropy_with_logits(
        pred[:, :, P:], y[:, :, P:], reduction="none"
    ).mean(2)
    return ((err + 0.1 * touch) * mask).sum() / mask.sum().clamp_min(1)
