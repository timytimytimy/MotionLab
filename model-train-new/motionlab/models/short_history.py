"""A feedforward muscle policy with an explicit, finite causal history."""

import math

import torch
from torch import nn

# proprioception, last command, COM position/velocity, feet, support, peak, goal.
CURRENT = 429 + 354 + 3 + 3 + 8 + 2 + 2
CONDITION = 4
INTERVAL = 31 + 3 + 2 + 1
HISTORY = 6
OBS = CURRENT + CONDITION + HISTORY * INTERVAL
EXTRA = 3
MUSCLES = 354


class Excitation:
    """Invertible, symmetric map from a Gaussian to muscle excitation.

    'tangent' follows the logistic in [0.1, 0.9], extends its tangent toward
    each boundary, then uses a C1 reciprocal tail. Both maps admit the same
    stance centre without placing the muscles at an absorbing hard clamp.
    """

    join = math.log(9.0)
    slope = 0.09
    tail = 1.0e-4
    end = join + (0.1 - tail) / slope

    def __init__(self, kind="logit"):
        if kind not in ("logit", "tangent"):
            raise ValueError("Unknown excitation map")
        self.kind = kind

    def inverse(self, x):
        if self.kind == "logit":
            return torch.logit(x, eps=1e-5)
        p = torch.minimum(x, 1 - x).clamp_min(1e-5)
        dist = torch.where(
            p < self.tail,
            self.end + (self.tail / p - 1) * (self.tail / self.slope),
            self.join + (0.1 - p) / self.slope,
        )
        return torch.where(
            p >= 0.1, torch.logit(x, eps=1e-5), torch.where(x < 0.5, -dist, dist)
        )

    def __call__(self, z):
        if self.kind == "logit":
            return z.sigmoid()
        d = z.abs()
        t = (d - self.end).clamp_min(0) * (self.slope / self.tail)
        p = torch.where(
            d >= self.end, self.tail / (1 + t), 0.1 - (d - self.join) * self.slope
        )
        return torch.where(d <= self.join, z.sigmoid(), torch.where(z < 0, p, 1 - p))

    def log_jacobian(self, z):
        base = nn.functional.logsigmoid(z) + nn.functional.logsigmoid(-z)
        if self.kind == "logit":
            return base
        d = z.abs()
        t = (d - self.end).clamp_min(0) * (self.slope / self.tail)
        return torch.where(d <= self.join, base, math.log(self.slope) - 2 * t.log1p())


def dense(n, m):
    return nn.Sequential(nn.Linear(n, m), nn.LayerNorm(m), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(dense(width, width), dense(width, width))
        self.gate = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x + self.gate.sigmoid() * self.branch(x)


class ShortHistoryActor(nn.Module):
    """No reference trajectory, phase input, muscle templates or hidden actuators."""

    def __init__(self, sigma=0.1, *, mapping="logit"):
        super().__init__()
        self.excite = Excitation(mapping)
        self.history = nn.Sequential(dense(HISTORY * INTERVAL, 256), dense(256, 128))
        self.body = nn.Sequential(dense(CONDITION, 64), dense(64, 32))
        self.trunk = nn.Sequential(
            dense(CURRENT + CONDITION + 128 + 32, 512), Residual(512), Residual(512)
        )
        self.head = nn.Linear(512, MUSCLES)
        nn.init.normal_(self.head.weight, std=0.005 / math.sqrt(512))
        nn.init.constant_(self.head.bias, math.log(0.1 / 0.9))
        self.log_std = nn.Parameter(torch.full((MUSCLES,), math.log(sigma)))

    @torch.no_grad()
    def initialize_stance(self, activation):
        # One initialization, from a static reset. No residual controller at runtime.
        a = torch.as_tensor(activation, dtype=self.head.bias.dtype)
        if a.shape != self.head.bias.shape or not ((a >= 0) & (a <= 1)).all():
            raise ValueError("Invalid standing activation")
        self.head.bias.copy_(self.excite.inverse(a))

    def forward(self, obs):
        raw, body, history = obs.split([CURRENT, CONDITION, HISTORY * INTERVAL], -1)
        features = torch.cat((raw, body, self.body(body), self.history(history)), -1)
        return self.head(self.trunk(features))


class Value(nn.Module):
    def __init__(self, input_dim=OBS + EXTRA):
        super().__init__()
        self.net = nn.Sequential(
            dense(input_dim, 512),
            dense(512, 512),
            dense(512, 256),
            dense(256, 128),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)
