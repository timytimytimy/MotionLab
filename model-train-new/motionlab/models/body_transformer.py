"""Body attention over simultaneous measurements with five causal samples per token.

The actor implements MotionLab's sequence, replay_window and online control
interfaces. BodyActorCritic adds learned exploration and a separate value query
for trainers that consume policy distributions. Optional target tokens belong to
a tracking expert only. Default actors require no clock or reference.
"""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from motionlab.body.token_layout import CONDITIONS, SEGMENTS, BodyLayout
from motionlab.models.body_window import WINDOW, BodyHistory, BodyWindow


def _embed(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))


class BodyTokenizer(nn.Module):
    """Per-kind encoders share parameters over channels, never over time order."""

    def __init__(self, layout, width, rich):
        super().__init__()
        self.rich = rich
        self.m = len(layout.muscles)
        self.j = len(layout.joints)
        self.primary = len(layout.indices)
        self.sensors = self.primary + (3 * self.m + 24 if rich else 0)
        self.conditions = len(CONDITIONS) + (5 * len(SEGMENTS) + 1 if rich else 0)
        words, ids = layout.roles(rich)
        self.vocabulary = words
        self.register_buffer(
            "roles", torch.tensor(ids, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "limits", torch.tensor(layout.ranges, dtype=torch.float32), persistent=False
        )
        self.identity = nn.Embedding(len(words) + 1, width, padding_idx=0)
        nn.init.normal_(self.identity.weight, std=width**-0.5)
        with torch.no_grad():
            self.identity.weight[0].zero_()
        # Two flags (sample available, previous command available) distinguish
        # episode padding from zeros measured at rest.
        self.muscle = _embed(WINDOW * (7 if rich else 4), width)
        self.joint = _embed(WINDOW * 4 + 2, width)
        self.root = _embed(WINDOW * 14, width)
        self.progress = _embed(WINDOW * 3, width)
        self.attribute = _embed(1, width)
        if rich:
            self.balance = _embed(WINDOW * 7, width)
            self.segment = _embed(5, width)
        self.normalize = nn.LayerNorm(width)

    @property
    def count(self):
        return len(self.roles) - self.m

    def forward(self, frames, condition):
        # [decision, five most recent times, sensor|issued|drop|peak|valid|known]
        n = len(frames)
        sensor, last, progress, valid, known = frames.split(
            (self.sensors, self.m, 2, 1, 1), dim=-1
        )
        primary = sensor[..., : self.primary]
        root, angle, speed, dq, act = primary.split((7, self.j, 6, self.j, self.m), -1)
        muscle = [act.unsqueeze(-1), last.unsqueeze(-1)]
        if self.rich:
            extra = sensor[..., self.primary :]
            muscle.append(extra[..., : 3 * self.m].reshape(n, WINDOW, self.m, 3))
        muscle += [x.unsqueeze(-2).expand(-1, -1, self.m, -1) for x in (valid, known)]

        def tokens(parts):
            return torch.cat(parts, -1).transpose(1, 2).flatten(2)

        muscle_tokens = self.muscle(tokens(muscle))
        # Preserve the unclamped joint angle, including small physical overshoots.
        low, high = self.limits.unbind(1)
        fraction = ((angle - low) / (high - low)) * valid
        joint_features = torch.stack(
            (angle, dq, fraction, valid.expand_as(angle)), dim=-1
        )
        joints = torch.cat(
            (joint_features.transpose(1, 2).flatten(2), self.limits.expand(n, -1, -1)),
            -1,
        )
        attrs = condition[:, : len(CONDITIONS)]
        parts = [
            muscle_tokens,
            self.joint(joints),
            self.root(torch.cat((root, speed, valid), -1).flatten(1))[:, None],
            self.progress(torch.cat((progress, valid), -1).flatten(1))[:, None],
            self.attribute(attrs[..., None]),
        ]
        if self.rich:
            measured = extra[..., 3 * self.m :].reshape(n, WINDOW, 4, 6)
            parts += [
                self.balance(
                    tokens([measured, valid.unsqueeze(2).expand(-1, -1, 4, -1)])
                ),
                self.segment(
                    condition[:, len(CONDITIONS) : -1].reshape(n, len(SEGMENTS), 5)
                ),
                self.attribute(condition[:, None, -1:]),
            ]
        roles = self.identity(self.roles).sum(1)
        observed = self.normalize(torch.cat(parts, 1) + roles[: self.count])
        return observed, roles[self.count :].expand(n, -1, -1)


def _decoder(width, heads, depth):
    return nn.ModuleList(
        nn.TransformerDecoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation=F.silu,
            batch_first=True,
            norm_first=True,
        )
        for _ in range(depth)
    )


class BodyTransformer(BodyWindow):
    """Deterministic 354-muscle actor. Width and depth can be reduced in tests."""

    architecture = "e2e-body-transformer-v1"

    def __init__(
        self,
        layout: BodyLayout,
        *,
        rich=True,
        width=128,
        heads=4,
        depth=6,
        decoder_depth=6,
        max_frames=32,
        use_action=True,
        history_stride=1,
        center=None,
        scale=None,
        body_center=None,
        body_scale=None,
        target_shape=None,
    ):
        super().__init__()
        if min(width, heads, depth, decoder_depth, max_frames) < 1 or width % heads:
            raise ValueError("Invalid attention dimensions or microbatch")
        self.layout = layout
        self.config = dict(
            rich=rich,
            width=width,
            heads=heads,
            depth=depth,
            decoder_depth=decoder_depth,
            max_frames=max_frames,
            use_action=use_action,
        )
        # Change the sampling clock only. The five tokens still span 160 ms.
        if history_stride not in (1, 2, 4):
            raise ValueError("Unsupported temporal subsampling")
        self.history_stride = history_stride
        if history_stride != 1:
            self.config["history_stride"] = history_stride
        self.muscles = len(layout.muscles)
        self.memory_size = width
        self.tokens = BodyTokenizer(layout, width, rich)
        self._register_inputs(layout, center, scale, body_center, body_scale)
        # Angles remain in radians for the geometric channel.
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                heads,
                4 * width,
                dropout=0.0,
                activation=F.silu,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        )
        self.encoder_norm = nn.LayerNorm(width)
        self.decoder = _decoder(width, heads, decoder_depth)
        self.motor_norm = nn.LayerNorm(width)
        self.excitation = nn.Linear(width, 1)
        if target_shape is not None:
            n, features = target_shape
            if min(n, features) < 1:
                raise ValueError("Expected at least one target and one feature")
            self.config["target_shape"] = (n, features)
            self.goal = _embed(features, width)
            self.goal_id = nn.Parameter(torch.randn(1, n, width) * width**-0.5)
            self.goal_norm = nn.LayerNorm(width)

    def _encode(self, window, condition):
        count = self.tokens.conditions
        x, query = self.tokens(window, condition[:, :count])
        if "target_shape" in self.config:
            n, k = self.config["target_shape"]
            if condition.shape[-1] != count + n * k:
                raise ValueError("This tracking actor requires its target")
            goal = condition[:, count:].reshape(len(window), n, k)
            x = torch.cat((x, self.goal_norm(self.goal(goal) + self.goal_id)), 1)
        elif condition.shape[-1] != count:
            raise ValueError("Unexpected goal for an unconditioned actor")
        for layer in self.encoder:
            x = layer(x)
        x = self.encoder_norm(x)
        for layer in self.decoder:
            query = layer(query, x)
        return x, self.motor_norm(query)

    def _policy(self, window, condition):
        encoded, motor = self._encode(window, condition)
        return self.excitation(motor).squeeze(-1).sigmoid(), encoded.mean(1)

    def replay_window(self, state, context, executed, start, stop):
        return self._replay(state, context, executed, start, stop, self._policy)

    def sequence(self, state, context, *, executed):
        return self.replay_window(state, context, executed, 0, len(state))

    def advance(self, state, ctx, memory=None, noise=None):
        (mean, summary), frames, peak = self._online(state, ctx, memory, self._policy)
        if noise is not None and noise.shape != mean.shape:
            raise ValueError("One noise value per muscle and lane")
        issued = mean if noise is None else (mean + noise).clamp(0.0, 1.0)
        return (
            mean,
            issued,
            BodyHistory(frames, issued.detach().to(mean), peak),
            summary,
        )

    def forward(self, state, context, memory=None):
        mean, _, cache, _ = self.advance(state, context, memory)
        return mean, cache

    def record(self):
        return dict(
            architecture=self.architecture,
            layout=self.layout.record(),
            config=self.config.copy(),
            state=self.state_dict(),
        )

    @classmethod
    def restore(cls, record):
        if record["architecture"] != cls.architecture:
            raise ValueError("Wrong body transformer version")
        with torch.random.fork_rng(devices=[]):
            stats = {
                key: record["state"][key]
                for key in ("center", "scale", "body_center", "body_scale")
            }
            model = cls(BodyLayout(**record["layout"]), **record["config"], **stats)
        if not torch.equal(model.index, record["state"]["index"].cpu()):
            raise ValueError("Inconsistent anatomical channel indices")
        model.load_state_dict(record["state"], strict=True)
        return model


class PolicyOutput(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor
    value: torch.Tensor

    def distribution(self):
        # A diagonal Gaussian *before* the actuator box. PPO must retain the
        # original sample for ratios, but only the clipped action enters history.
        return torch.distributions.Independent(
            torch.distributions.Normal(self.mean, self.std), 1
        )


class BodyActorCritic(nn.Module):
    """Attach value and exploration heads directly to the fitted actor."""

    architecture = "e2e-body-actor-critic-v1"
    lattice_modes = ("both", "latent", "action")

    def __init__(
        self, actor: BodyTransformer, *, value_depth=3, sigma=0.003, lattice_learn=None
    ):
        super().__init__()
        if not 0 < sigma < 1 or value_depth < 1:
            raise ValueError("Invalid exploration scale or value depth")
        if lattice_learn is not None and lattice_learn not in self.lattice_modes:
            raise ValueError("Unknown trainable Lattice branch")
        self.actor = actor
        width = actor.memory_size
        self.value_query = nn.Parameter(torch.randn(1, 1, width) * width**-0.5)
        self.decoder = _decoder(width, actor.config["heads"], value_depth)
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.noise = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.noise.weight)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma)))
        # Training-only relative log scales. Zeros reproduce the fixed sampler
        # without consuming any RNG or changing the standalone actor record.
        self.lattice_learn = lattice_learn
        self.lattice_log = None
        if lattice_learn is not None:
            self.lattice_log = nn.ParameterDict()
            for branch, size in (("latent", width), ("action", actor.muscles)):
                if lattice_learn in ("both", branch):
                    self.lattice_log[branch] = nn.Parameter(torch.zeros(size))
        self.to(actor.center)

    def _heads(self, frames, condition):
        return self.heads_with_motor(frames, condition)[:3]

    def heads_with_motor(self, frames, condition):
        """Also expose the existing decoder features to training-time samplers."""
        encoded, motor = self.actor._encode(frames, condition)
        value = self.value_query.expand(len(frames), -1, -1)
        for layer in self.decoder:
            value = layer(value, encoded)
        mean = self.actor.excitation(motor).squeeze(-1).sigmoid()
        allocation = self.noise(motor).squeeze(-1).softmax(-1) * self.actor.muscles
        std = self.log_sigma.clamp(-16.0, 0.0).exp() * allocation.clamp_min(1.0e-6)
        return mean, std, self.value(value)[:, 0, 0], motor

    def forward(self, state, context, *, executed, start=0, stop=None):
        """Reconstruct the distribution over a whole sequence or a PPO chunk."""
        return PolicyOutput(
            *self.actor._replay(
                state,
                context,
                executed,
                start,
                len(state) if stop is None else stop,
                self._heads,
            )
        )

    def advance(self, state, context, memory=None, *, white=None):
        """Deterministic if white is omitted. Pass standard normal draws to sample."""
        if white is not None and self.lattice_log is not None:
            raise ValueError("A learned Lattice policy must sample via Lattice.step")
        values, frames, peak = self.actor._online(state, context, memory, self._heads)
        policy = PolicyOutput(*values)
        if white is not None and white.shape != policy.mean.shape:
            raise ValueError("One independent noise draw per muscle and lane")
        raw = (
            policy.mean
            if white is None
            else policy.mean + policy.std * white.to(policy.mean)
        )
        applied = raw.clamp(0.0, 1.0)
        return policy, raw, BodyHistory(frames, applied.detach(), peak)

    def record(self):
        return dict(
            architecture=self.architecture,
            actor=self.actor.record(),
            depth=len(self.decoder),
            **({"lattice_learn": self.lattice_learn} if self.lattice_learn else {}),
            heads={
                k: v for k, v in self.state_dict().items() if not k.startswith("actor.")
            },
        )

    @classmethod
    def restore(cls, record):
        if record["architecture"] != cls.architecture:
            raise ValueError("Wrong actor-critic version")
        with torch.random.fork_rng(devices=[]):
            model = cls(
                BodyTransformer.restore(record["actor"]),
                value_depth=record["depth"],
                lattice_learn=record.get("lattice_learn"),
            )
        if any(k.startswith("actor.") for k in record["heads"]):
            raise ValueError("Unexpected duplicated actor weights")
        model.load_state_dict(
            {
                **{"actor." + k: v for k, v in model.actor.state_dict().items()},
                **record["heads"],
            },
            strict=True,
        )
        return model
