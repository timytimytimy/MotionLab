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

    def __init__(self, sigma=0.1):
        super().__init__()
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
        self.head.bias.copy_(torch.logit(a, eps=1e-5))

    def forward(self, obs):
        raw, body, history = obs.split([CURRENT, CONDITION, HISTORY * INTERVAL], -1)
        features = torch.cat((raw, body, self.body(body), self.history(history)), -1)
        return self.head(self.trunk(features))


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            dense(OBS + EXTRA, 512),
            dense(512, 512),
            dense(512, 256),
            dense(256, 128),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return self.net(obs).squeeze(-1)
