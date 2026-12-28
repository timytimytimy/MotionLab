"""Skill model utilities shared by archived studies."""

import copy

import numpy as np
import torch
from torch import nn

from motionlab.body.physics import independent, mj
from motionlab.experiments.studies._shared.conditional import GoalActor, code
from motionlab.experiments.studies._shared.demonstration import judge, rollout
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import Feedback
from motionlab.experiments.studies._shared.network import GaussianPolicy


class DepthLayer(nn.Module):
    """A continuous extra feedback term with an interval of command sensitivity."""

    def __init__(
        self, origin, embed, sy, low, high, rebase=False, localized=False, release=None
    ):
        super().__init__()
        if not high > low or (release is not None and release <= high):
            raise ValueError("Invalid command interval")
        self.low, self.high = float(low), float(high)
        self.release = release
        self.rebase = bool(rebase)
        self.register_buffer("origin", origin)
        self.register_buffer("embed", embed)
        self.register_buffer("sy", sy)
        self.register_buffer(
            "shift", torch.zeros(embed.shape[1]) if localized else None
        )
        hidden = int(not localized) + embed.shape[1]
        if sy.ndim not in (2, 3) or (sy.ndim == 3 and sy.shape[0] != hidden):
            raise ValueError("Expected a shared matrix or a matrix per feature")
        self.w = nn.Parameter(torch.zeros(hidden, sy.shape[-1]))
        self.curvature = nn.Parameter(torch.zeros(()))
        self.gain = nn.Parameter(torch.ones(()))

    def combine(self, base, offset):
        # A saturated command might be far below 0 or above 1. An optional
        # new head starts at what the actuator actually received.
        return (base.clamp(0, 1) if self.rebase else base) + offset

    def features(self, obs):
        if self.shift is not None:
            # Learned state-selective neurons. A rising-state synapse can be
            # optimized without also changing every earlier muscle command.
            z = (obs[..., : len(self.origin)] - self.origin) @ self.embed + self.shift
            return torch.tanh(z.relu())
        z = (
            torch.tanh(
                ((obs[..., : len(self.origin)] - self.origin) @ self.embed) * 0.55
            )
            / 0.55
        )
        return torch.cat([z, torch.ones_like(z[..., :1]) * 0.32], -1)

    def direction(self, obs, w):
        z = self.features(obs).unsqueeze(-1) * w
        if self.sy.ndim == 3:
            return z.flatten(-2) @ self.sy.permute(0, 2, 1).reshape(
                -1, self.sy.shape[1]
            )
        return z.sum(-2) @ self.sy.T

    def local(self, c):
        rising = ((c - code(self.low)) / (code(self.high) - code(self.low))).clamp(0, 1)
        if self.release is None:
            return rising
        falling = (
            (code(self.release) - c) / (code(self.release) - code(self.high))
        ).clamp(0, 1)
        return torch.minimum(rising, falling)

    def command_gain(self, t):
        return self.gain + self.curvature * (1 - t)

    def forward(self, obs, c):
        t = self.local(c)
        gate = t * self.command_gain(t)
        return gate[..., None] * self.direction(obs, self.w)


class SkillPolicy(GaussianPolicy):
    def __init__(self, actor, origin, embed, sy, *, gated=False):
        super().__init__()
        self.actor = actor
        self.extra = nn.ModuleList()
        self.gated = gated
        self.register_buffer("origin", origin)
        self.register_buffer("embed", embed)
        self.register_buffer("sy", sy)
        self.slope = nn.Parameter(torch.zeros(embed.shape[1], sy.shape[1]))
        self.curvature = nn.Parameter(torch.zeros(()))
        self.gain = nn.Parameter(torch.ones(()))

    @property
    def log_std(self):
        return self.actor.log_std

    @property
    def q(self):
        return self.actor.q

    def command_gain(self, cmd):
        return self.gain + (1 - cmd) * self.curvature

    def gains(self, cmd):
        g = cmd * self.command_gain(cmd)
        return g[..., None, None] * self.slope

    def offset(self, obs, weights):
        z = ((obs[..., :177] - self.origin) @ self.embed).tanh()
        if self.gated:
            n = z.shape[-1] if self.gated is True else int(self.gated)
            z = torch.cat((z[..., :n] * z[..., :1].square(), z[..., n:]), -1)
        offset = (z.unsqueeze(-1) * weights).sum(-2) @ self.sy.T
        return offset

    def decode(self, obs, cmd, weights):
        return self.actor.act(obs, cmd) + self.offset(obs, weights)

    def forward(self, x):
        if not self.extra:
            mean, value, z = self.actor(x)
            return mean + self.offset(x, self.gains(x[..., -1])), value, z
        obs, c = x[..., :-1], x[..., -1]
        z = (
            self.actor.body.embed(obs) - self.actor.body.center
        ) / self.actor.body.scale
        value = self.actor.critic(torch.cat((z, c[..., None]), -1)).flatten()
        return self.act(obs, c), value, z

    def act(self, obs, cmd, *, last_gain=None, last_weight=None):
        cmd = torch.as_tensor(cmd, dtype=obs.dtype, device=obs.device)
        low = cmd.clamp(max=1.0) if self.extra else cmd
        out = self.decode(obs, low[..., None], self.gains(low))
        for i, layer in enumerate(self.extra):
            if i == len(self.extra) - 1 and (
                last_gain is not None or last_weight is not None
            ):
                local = layer.local(cmd)
                gain = layer.command_gain(local) if last_gain is None else last_gain
                weight = layer.w if last_weight is None else last_weight
                y = (local * gain)[..., None] * layer.direction(obs, weight)
            else:
                y = layer(obs, cmd)
            out = layer.combine(out, y)
        return out

    def checkpoint(self):
        return {
            "architecture": "skill-v1",
            "gated": self.gated,
            "extensions": [
                (
                    layer.low,
                    layer.high,
                    layer.rebase,
                    layer.shift is not None,
                    layer.release,
                )
                for layer in self.extra
            ],
            "mujoco": mj.__version__,
            "state": self.state_dict(),
            "dim": self.actor.body.dim,
        }

    def respace(self, target, half):
        """Move the two endpoints of a command interpolation band, never a joint limit."""
        if not 0 < half <= target - 120:
            raise ValueError("Keep the original command outside the new band")
        net = copy.deepcopy(self)
        layers = [a for a in net.extra if a.high == target and a.release is not None]
        if not layers:
            raise ValueError("No bounded feedback at this command")
        for layer in layers:
            layer.low, layer.release = target - half, target + half
        return net

    def frontier(self, target):
        """Keep a verified partial interval for the next policy search.

        Only the parameterization of the last command response changes.
        Endpoints are in millimetres, never joint coordinates. A trained
        quadratic response can be restricted without refitting the actor.
        """
        net = copy.deepcopy(self)
        if not net.extra:
            raise ValueError("No extension to restrict")
        layer = net.extra[-1]
        if (
            layer.release is not None
            or not layer.low < target < layer.high
            or any((a.release or a.high) > target for a in net.extra[:-1])
        ):
            raise ValueError("Choose an interior point above the previous frontier")
        f = (target - layer.low) / (layer.high - layer.low)
        with torch.no_grad():
            layer.gain.copy_(f * layer.command_gain(f))
            layer.curvature.mul_(f * f)
        layer.high = float(target)
        return net

    def extend_from(self, branch):
        """Combine independent training branches only when they share one base.

        A later response must be silent below the frontier. Earlier feedback
        corrections must be inactive at its trained endpoint. Interpolated
        commands inside the overlap still require independent physical tests.
        """
        left, right = self.checkpoint(), branch.checkpoint()
        common = next(
            (i for i, a in enumerate(self.extra) if a.release is not None),
            len(self.extra),
        )
        if (
            len(branch.extra) <= common
            or left["gated"] != right["gated"]
            or left["extensions"][:common] != right["extensions"][:common]
            or any(a.release is None or a.rebase for a in self.extra[common:])
        ):
            raise ValueError("Incompatible branch structure")
        for key, weight in self.state_dict().items():
            if key.startswith("extra.") and int(key.split(".")[1]) >= common:
                continue
            if key not in right["state"] or not torch.equal(
                weight, right["state"][key]
            ):
                raise ValueError("The branches have different learned bases")
        lower = max([160.0, *(a.high for a in self.extra)])
        upper = max([lower, *(a.release or a.high for a in self.extra)])
        net = copy.deepcopy(self)
        for layer in branch.extra[common:]:
            if layer.low < lower or layer.high < upper:
                raise ValueError("Extension changes an already trained endpoint")
            net.extra.append(copy.deepcopy(layer))
        return net

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck["architecture"] != "skill-v1" or ck["mujoco"] != mj.__version__:
            raise ValueError("Unmatched skill")
        z = ck["state"]
        actor = GoalActor(Feedback(z["actor.body.q"], "abs", ck["dim"]))
        net = cls(actor, z["origin"], z["embed"], z["sy"], gated=ck.get("gated", False))
        for i, spec in enumerate(ck.get("extensions", [])):
            args = [z[f"extra.{i}.{name}"] for name in ("origin", "embed", "sy")]
            net.extra.append(DepthLayer(*args, *spec))
            z.setdefault(f"extra.{i}.gain", torch.ones(()))
        z.setdefault("curvature", torch.zeros(()))
        z.setdefault("gain", torch.ones(()))
        net.load_state_dict(z)
        return net.eval()


@torch.no_grad()
def explore(m, initial, net, goals, params, threads, *, errors=None):
    encoded = torch.tensor(code(goals), dtype=torch.float32).view(-1, 1)

    def act(x, load, _):
        obs = torch.tensor(np.column_stack((x, load)), dtype=torch.float32)
        return net.decode(obs, encoded, params).clamp(0, 1).numpy()

    shape = (PERIOD, len(goals), m.nu)
    if errors is None:
        errors = np.zeros(shape)
    if errors.shape != shape:
        raise ValueError("Expect a noise sample per tick, lane and muscle")
    return rollout(m, initial, act, errors, threads)


def summary(run, goals, *, period=PERIOD):
    h = run["metrics"]
    w = run["loads"]
    z = h[:, :, 2]
    joints = run["joints"]
    bad = (
        (np.max(abs(h[:, :, :2]), 2) >= 30)
        | (h[:, :, 3] >= 30)
        | (w[:, :, :, :2].min((2, 3)) <= 0)
        | (w[:, :, :, 2].max(2) >= 1)
    )
    valid = ~np.maximum.accumulate(bad, axis=0)
    depth = np.where(valid, z, 0).max(0)
    tail = abs(z[-50:]).max(0)
    speed = abs(np.diff(z[-51:], axis=0)).max(0) * 100
    error = abs(joints[-50:, :, 1::3] - joints[0, :, 1::3]).max((0, 2))
    drift = abs(h[:, :, :2]).max((0, 2))
    slip = h[:, :, 3].max(0)
    maxank = joints[:, :, 2::3].max((0, 2))
    stood = judge(run, 0.01, period=period)[:, 0]
    hit = stood & (depth >= goals) & (depth <= goals + 5)
    return {
        "depth": depth,
        "tail": tail,
        "speed": speed,
        "error": error,
        "drift": drift,
        "slip": slip,
        "maxank": maxank,
        "stood": stood,
        "hit": hit,
        "valid": valid.sum(0),
    }


def measures(r, s, m):
    """Columns are independent rollouts, rows are outcomes in mm, degrees or mm/s."""
    h = r["metrics"]
    j = r["joints"]
    x = h[:, :, 2]
    n = h.shape[1]

    def flat(x):
        return np.moveaxis(x, 1, -1).reshape(-1, n)

    ends = np.linspace(PERIOD - 50, PERIOD - 1, 6).astype(int)
    ids = independent(m)
    q = np.rad2deg(r["states"][:, :, m.jnt_qposadr[ids]])
    lo, hi = np.rad2deg(m.jnt_range[ids].T)
    over = np.maximum(lo - q.min(0), q.max(0) - hi)
    return (
        s["depth"][None],
        flat(h[9::10, :, :2]),
        flat(h[9::10, :, 3]),
        flat(j[2::3, :, 2::3]),
        flat(np.diff(x, axis=0)[ends - 1]) * 100,
        flat(x[ends]),
        flat(j[ends, :, 1::3] - j[0, :, 1::3]),
        over.T,
    )


def expand(ref, sy):
    """Add directions seen in this policy's own muscle commands, orthogonal to the mechanical basis."""
    u = ref["u"] - ref["u"][:1]
    mat = sy.numpy()
    _, _, v = np.linalg.svd(u - (u @ mat) @ mat.T, full_matrices=False)
    return torch.from_numpy(np.column_stack([mat, v[:6].T]).astype("f"))
