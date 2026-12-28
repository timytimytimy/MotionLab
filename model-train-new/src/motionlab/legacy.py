"""Earlier latent actor architecture, loaded only for family-ppo-v1 policies."""

import mujoco as mj
import torch
from torch import nn

from motionlab.models import FamilyMotor


def head(width, out):
    return nn.Sequential(nn.Linear(width, 96), nn.Tanh(), nn.Linear(96, out))


TRANSFER = {"options", "transfer"}
MODES = ("gain", "active", "strength", "response", "blend", "options", "transfer")


class FamilyActor(nn.Module):
    def __init__(
        self, student, mode, sigma, interval, scale, local=False, patterns=None
    ):
        super().__init__()
        if mode not in MODES or min(sigma, interval, scale) <= 0:
            raise ValueError("Invalid stochastic action settings")
        self.student = student.float().eval().requires_grad_(False)
        self.mode = mode
        self.count = 0
        self.local = local
        if local and not self.episodic:
            raise ValueError("Local body code only applies to contextual policies")
        self.modes = self.student.body.axes.shape[1] // self.student.body.base.shape[1]
        self.sigma = sigma
        self.interval = interval
        self.scale = scale
        if self.episodic:
            if student.response_map is None:
                raise ValueError("Need a family with learned response factors")
            self.modes = student.response_context.shape[1]
            width = 4 * len(student.origin)
            if local:
                width += student.encoder.shape[1]
            outputs = self.modes
            if mode in TRANSFER:
                if (
                    patterns is None
                    or patterns.ndim != 2
                    or patterns.shape[1] != self.modes
                    or not len(patterns)
                ):
                    raise ValueError("Need measured feedback vectors")
                self.register_buffer("patterns", patterns.detach().float())
                # Action 0 retains the online Student, action 1 uses the shared
                # response. All other vectors come from training, never a test.
                self.count = 1 + len(patterns)
                outputs = self.count * (2 if mode == "transfer" else 1)
            self.policy = nn.Linear(width, outputs, bias=False)
            self.critic = nn.Linear(width, 1, bias=False)
            nn.init.zeros_(self.policy.weight)
            nn.init.zeros_(self.critic.weight)
            return
        width = (
            len(student.body.center)
            + len(student.body.base)
            + self.modes
            + len(student.origin)
        )
        self.policy = head(width, self.modes)
        self.critic = head(width, 1)
        for net in (self.policy, self.critic):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    @property
    def episodic(self):
        return self.mode in {"strength", "response", "blend"} | TRANSFER

    def explore(self, prediction, draw):
        if not self.count:
            return prediction + self.sigma * draw
        logits = prediction[..., : self.count]
        cdf = logits.softmax(-1).cumsum(-1)
        chosen = (draw[..., :1] >= cdf[..., :-1]).sum(-1, keepdim=True)
        token = torch.zeros_like(logits).scatter_(-1, chosen, 1.0)
        if self.mode == "transfer":
            token = torch.cat(
                (token, prediction[..., self.count :] + self.sigma * draw[..., 1:2]), -1
            )
        return token

    def selected(self, factors, token):
        """Only the feedback component changes. There is no motion playback."""
        bank = self.patterns.expand(*factors.shape[:-1], *self.patterns.shape)
        directions = torch.cat([factors.unsqueeze(-2), bank], -2)
        idx = token[..., : self.count].argmax(-1, keepdim=True)
        result = directions.gather(
            -2, idx[..., None].expand_as(factors.unsqueeze(-2))
        ).squeeze(-2)
        if self.mode == "transfer":
            residual = token[..., self.count :].gather(-1, idx)
            result = result + residual * (result - factors)
        return result

    def context(self, c):
        return self.student.encode(c), (
            c.to(self.student.origin) - self.student.origin
        ) / self.student.units

    def sense(self, state, context, memory=None):
        latent, condition = context
        if self.episodic:
            u, h, error, base = self.student(state, latent, memory, details="response")
            signed = torch.cat((condition.relu(), (-condition).relu()), -1)
            features = torch.cat((signed, signed.square()), -1)
            if self.local:
                # Continuous anatomy features, not an ID of a known stance.
                features = torch.cat((features, latent[..., : -self.modes]), -1)
            return features, u, latent[..., -self.modes :], base, error, h
        u, h, axes, projection, error = self.student(
            state, latent, memory, details=True
        )
        features = torch.cat(
            [error.tanh(), h, (100 * projection).tanh(), condition], -1
        )
        return features, u, axes, projection, h

    def decode(self, signal, choice):
        if self.episodic:
            _, u, factors, base, error, h = signal
            if self.count:
                return self.student.respond(
                    h, error, base, self.selected(factors, choice)
                )[0]
            if self.mode == "strength":
                strength = choice.sum(-1, keepdim=True) / self.modes**0.5
                return (u + strength * (u - base)).clamp(0.0, 1.0)
            if self.mode == "blend":
                choice = choice.sum(-1, keepdim=True) / self.modes**0.5
            return self.student.respond(h, error, base, factors * (1.0 + choice))[0]
        _, u, axes, projection, _ = signal
        effect = projection if self.mode == "gain" else self.scale
        return (u + (axes * (effect * choice)[..., None, :]).sum(-1)).clamp(0.0, 1.0)

    @torch.no_grad()
    def controller(self, c, *, feedback=True):
        if not feedback:
            raise ValueError("Use the original Student for feedback ablations")
        context = self.context(torch.as_tensor(c))
        memory = None
        held = None
        count = 0

        def forward(state):
            nonlocal memory, held, count
            signal = self.sense(state, context, memory)
            memory = signal[-1]
            if count % self.interval == 0:
                held = self.policy(signal[0])
            count += 1
            return self.decode(signal, held)

        return forward

    def save(self, path, meta):
        torch.save(
            {
                "architecture": "family-ppo-v1",
                "meta": meta,
                "mode": self.mode,
                "local": self.local,
                "sigma": self.sigma,
                "interval": self.interval,
                "scale": self.scale,
                "state": self.state_dict(),
            },
            path,
        )

    @classmethod
    def from_record(cls, record):
        if (
            record["architecture"] != "family-ppo-v1"
            or record["meta"]["mujoco"] != mj.__version__
        ):
            raise ValueError("Wrong actor or physics version")
        sd = record["state"]
        student = FamilyMotor.from_state(
            {k[8:]: v for k, v in sd.items() if k.startswith("student.")}
        )
        actor = cls(
            student,
            local=record.get("local", False),
            patterns=sd.get("patterns"),
            **{k: record[k] for k in ("mode", "sigma", "interval", "scale")},
        )
        actor.load_state_dict(sd)
        return actor, record["meta"]
