"""A stochastic skill choice per squat, decoded from the *live* state at 100 Hz.

The extra policy learns to modulate the feedback gains for a commanded depth.
There is no reference lookup, time input or offline action label.
"""

import copy

import numpy as np
import torch
from torch import nn

from bilateral import validate
from conditional import GoalActor, code
from demonstrations import judge, rollout
from environment import PERIOD
from imitate import Feedback
from network import GaussianPolicy
from physics import arms, basis, gains, mj


def features(m, actor, initial, run, width, *, arms_included=False):
    """Whiten leading state variations measured in an autonomous nominal rollout."""
    validate(m, actor.body.q)
    x = run["states"][:-1]
    scales = actor.body.scale[:177].numpy()
    a = (x[:, :177] - initial[:177]) / scales
    _, s, v = np.linalg.svd(a, full_matrices=False)
    embed = (v[:width] / s[:width, None] * len(x) ** 0.5).T / scales[:, None]
    d = mj.MjData(m)
    jac = []
    for state in x[::10]:
        d.qpos[:] = state[: m.nq]
        mj.mj_forward(m, d)
        jac.append(arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None])
    mat = np.mean(jac, 0)
    shared = mat[274:314, 17:24] + mat[314:, 24:31]
    synergy = np.zeros((354, 8))
    synergy[274:314, :7] = synergy[314:, :7] = shared
    synergy[:, 7] = mat[:, 0]
    if arms_included:
        synergy = np.column_stack(
            (synergy, mat[:, 4] + mat[:, 11], mat[:, 6] + mat[:, 13])
        )
    sy = np.linalg.qr(synergy)[0]
    return [torch.as_tensor(t, dtype=torch.float32) for t in (initial[:177], embed, sy)]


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


def assemble():
    import argparse
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Assemble one conditional actor. Always revalidate the result."
    )
    parser.add_argument("weight", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spacing", type=int, nargs=2, metavar=("GOAL", "HALF"))
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--frontier", type=int)
    args = parser.parse_args()
    if not args.extension and not args.spacing and args.frontier is None:
        parser.error("Choose a spacing, an extension or a frontier")
    torch.set_num_threads(1)
    net = SkillPolicy.load(args.weight)
    sources = [args.weight]
    if args.spacing:
        net = net.respace(*args.spacing)
    if args.extension:
        net = net.extend_from(SkillPolicy.load(args.extension))
        sources.append(args.extension)
    if args.frontier is not None:
        net = net.frontier(args.frontier)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(net.checkpoint(), args.out / "policy.pt")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "initial_sha256": [
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                ],
                "spacing": args.spacing,
                "frontier": args.frontier,
                "mujoco": mj.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    assemble()
