"""Feedback utilities shared by archived studies."""

import numpy as np
import torch
from torch import nn

from motionlab.body.physics import mj
from motionlab.data.sensors import Sensors
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.studies._shared.environment import PERIOD


class Feedback(nn.Module):
    def __init__(self, q, mode, dim=192):
        super().__init__()
        self.register_buffer("q", q)
        self.mode = mode
        self.dim = dim
        d = 177 + q.shape[1] + 2
        self.register_buffer("center", torch.zeros(d))
        self.register_buffer("scale", torch.ones(d))
        self.register_buffer("bias", torch.zeros(354))
        self.register_buffer("amplitude", torch.ones(354))
        self.encoder = nn.Sequential(
            nn.Linear(d, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU()
        )
        self.head = nn.Linear(dim, 354)
        self.skip = nn.Linear(d, 354, bias=False)
        nn.init.zeros_(self.skip.weight)

    def embed(self, x):
        return torch.cat([x[..., :177], x[..., 177:531] @ self.q, x[..., 531:]], -1)

    def init(self, x, u):
        z = self.embed(x).reshape(-1, len(self.center))
        self.center.copy_(z.mean(0))
        self.scale.copy_(z.std(0).clamp_min(0.005))
        self.scale[-2:].clamp_min_(150)
        us = (u - x[..., 177:531] if self.mode == "delta" else u).reshape(-1, 354)
        self.bias.copy_(us.mean(0))
        self.amplitude.copy_(us.std(0).clamp_min(0.03 if self.mode == "abs" else 0.006))

    def forward(self, x):
        z = (self.embed(x) - self.center) / self.scale
        command = self.bias + self.amplitude * (
            self.head(self.encoder(z)) + self.skip(z)
        )
        if self.mode == "delta":
            command = command + x[..., 177:531]
        return command


def load_net(path):
    chk = torch.load(path, weights_only=True, map_location="cpu")
    if (
        chk.get("mujoco", mj.__version__) != mj.__version__
        or chk.get("goal", 120) != 120
    ):
        raise ValueError("Engine version or task differs from checkpoint")
    net = Feedback(chk["state"]["q"], chk["mode"], chk["dim"])
    net.load_state_dict(chk["state"])
    return net.eval()


@torch.no_grad()
def test(m, initial, net, reps=1):
    first = Sensors(m, initial[: m.nq])
    latest = None

    def update(f):
        nonlocal latest
        latest = f

    def action(d, x, i):
        if latest is None:
            d.ctrl[:] = d.act
            mj.mj_forward(m, d)
            update(first.initial_contact(d))
        obs = torch.from_numpy(np.concatenate((x, latest))).float()
        return net(obs).clip(0, 1).double().numpy()

    run = evaluate(
        {"initial": initial, "period": PERIOD}, action, reps, m, observe_contact=update
    )
    return run
