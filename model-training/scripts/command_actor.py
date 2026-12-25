"""Unloaded CPU interface. Inputs never include a reference index, goal encoder, or critic."""

from copy import deepcopy

import torch
from check_transfer import row_plan
from torch import nn


def check(x, width, n=None):
    if (
        x.ndim != 2
        or x.shape[1] != width
        or not len(x)
        or (n is not None and n != len(x))
        or not torch.isfinite(x).all()
    ):
        raise ValueError("invalid input")


class Command(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(width + 3, 256), nn.SiLU(), nn.Linear(256, 32), nn.Tanh()
        )

    def forward(self, body, request):
        check(body, self.width)
        check(request, 3, len(body))
        if not ((request[:, [0, 2]] == 0) | (request[:, [0, 2]] == 1)).all():
            raise ValueError("binary start and bottom")
        return self.net(torch.cat([body, request], -1))


class Actor(nn.Module):
    """Transfer the frozen 354 decoder, keeping untrained local heads separate."""

    def __init__(self, teacher, old, new, hand, shoulder):
        super().__init__()
        if (len(old), len(new), len(hand), len(shoulder)) not in (
            (354, 436, 62, 20),
            (354, 438, 62, 22),
        ):
            raise ValueError("inventory")
        plan = row_plan(old + hand + shoulder, new)
        if None in plan:
            raise ValueError("incomplete")
        self.register_buffer("order", torch.tensor(plan), persistent=False)
        self.parts = (tuple(old), tuple(hand), tuple(shoulder))
        self.names = tuple(new)
        self.norm = deepcopy(teacher.obs_norm).requires_grad_(False)
        self.dec = deepcopy(teacher.dec).requires_grad_(False)
        self.command = Command(2141)
        self.hand = self.head(40 * 2 + 62 * 2, 62)
        self.shoulder_width = 20 + 2 * len(shoulder)
        self.shoulder = self.head(self.shoulder_width, len(shoulder))

    @staticmethod
    def head(width, n):
        net = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, n))
        # Initial 0.1 is only the upstream diagnostic baseline.
        nn.init.zeros_(net[-1].weight)
        nn.init.constant_(net[-1].bias, -2.1972245773362196)
        return net

    def decode(self, body, z, hand, shoulder):
        check(body, 2141)
        check(z, 32, len(body))
        check(hand, 204, len(body))
        check(shoulder, self.shoulder_width, len(body))
        if (z.abs() > 1).any():
            raise ValueError("latent range")
        common = self.dec(torch.cat([z, self.norm(body)], -1))
        return torch.sigmoid(
            torch.cat([common, self.hand(hand), self.shoulder(shoulder)], -1)
        ).index_select(-1, self.order)

    def forward(self, body, request, hand, shoulder):
        return self.decode(body, self.command(self.norm(body), request), hand, shoulder)

    def legacy_forward(self, body, request, hand, shoulder):
        """Keep the original 354-wide sigmoid kernel before scattering."""
        check(body, 2141)
        check(hand, 204, len(body))
        check(shoulder, self.shoulder_width, len(body))
        x = self.norm(body)
        z = self.command(x, request)
        common = self.dec(torch.cat([z, x], -1)).sigmoid()
        return torch.cat(
            [common, self.hand(hand).sigmoid(), self.shoulder(shoulder).sigmoid()], -1
        ).index_select(-1, self.order)

    def get_extra_state(self):
        return self.names, self.parts

    def set_extra_state(self, meta):
        if meta != self.get_extra_state():
            raise ValueError("action layout mismatch")


class Direct(nn.Module):
    """Random-start A control. Only unloaded session signals are allowed."""

    def __init__(self, names):
        super().__init__()
        self.names = tuple(names)
        self.n = len(self.names)
        if (
            self.n not in (436, 438)
            or len(set(self.names)) != self.n
            or not all(self.names)
        ):
            raise ValueError("names")
        self.trunk = nn.Sequential(
            nn.Linear(134 + 135 + self.n * 2 + 3, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
        )
        self.action = nn.Linear(256, self.n)
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.fill_(-2.1972245773362196)

    def get_extra_state(self):
        return self.names

    def set_extra_state(self, meta):
        if meta != self.names:
            raise ValueError("action layout mismatch")

    def forward(self, qpos, qvel, activation, previous, request):
        for x, w in zip(
            (qpos, qvel, activation, previous, request),
            (136, 135, self.n, self.n, 3),
            strict=True,
        ):
            check(x, w, len(qpos))
        if not ((request[:, [0, 2]] == 0) | (request[:, [0, 2]] == 1)).all():
            raise ValueError("binary start and bottom")
        for a in (activation, previous):
            if (a < 0).any() or (a > 1).any():
                raise ValueError("muscle range")
        q = qpos[:, 2:].clone()
        quat = q[:, 1:5].clone()
        nonzero = quat != 0
        if not nonzero.any(dim=1).all():
            raise ValueError("zero orientation")
        first = quat.gather(1, nonzero.long().argmax(dim=1, keepdim=True))
        q[:, 1:5] = torch.where(first < 0, -quat, quat)
        x = torch.cat([q, qvel, activation, previous, request], -1)
        return torch.sigmoid(self.action(self.trunk(x)))
