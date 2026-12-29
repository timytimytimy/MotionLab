"""Muscle policy with explicit, strictly causal action and observation history.

One stored token describes x[t], x[t]-x[t-1], the applied u[t-1] and measured
body geometry. The next command and any consequence of it are never inputs.
"""

from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from .recurrent import MuscleActor, layer


class History(NamedTuple):
    state: torch.Tensor
    executed: torch.Tensor
    tokens: torch.Tensor


class CausalLayer(nn.Module):
    """Pre-norm attention. The trainable delay bias is relative to the query."""

    def __init__(self, radius):
        super().__init__()
        self.radius = radius
        self.pre = nn.LayerNorm(256)
        self.qkv = nn.Linear(256, 768)
        self.delay = nn.Parameter(torch.zeros(4, radius + 1))
        self.mix = nn.Linear(256, 256)
        self.ff = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 256)
        )

    def forward(self, x, offset, local_only):
        t, n, _ = x.shape
        packed = self.qkv(self.pre(x)).view(t, n, 3, 4, 64)
        q, k, v = packed.permute(2, 1, 3, 0, 4).unbind(0)
        # Tensor layout: batch, heads, queries, keys. Never mix batch lanes.
        radius = 0 if local_only else self.radius
        bias = self.delay[:, offset.clamp(0, radius)]
        bias = bias.masked_fill((offset < 0) | (offset > radius), -torch.inf)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
        x = x + self.mix(y.permute(2, 0, 1, 3).reshape(t, n, 256))
        return x + self.ff(x)


class ActionTransformer(MuscleActor):
    architecture = "e2e-action-transformer-v2"
    # 1 + sum of layer radii = 32. Standard 32-wide masks in every layer
    # would accidentally give training much older observations than inference.
    radii = (10, 10, 11)
    window = 1 + sum(radii)
    memory_size = 256

    def __init__(
        self,
        index,
        center,
        scale,
        body_center,
        body_scale,
        muscles,
        *,
        local_only=False,
        use_action=True,
    ):
        super().__init__(index, center, scale, body_center, body_scale, muscles)
        self.local_only = local_only
        self.use_action = use_action
        self.motion = layer(2 * self.pose_dim, 64)
        self.activation = layer(2 * self.muscles, 64)
        self.previous = layer(self.muscles + 1, 64)
        self.layers = nn.ModuleList(CausalLayer(r) for r in self.radii)
        self.output_norm = nn.LayerNorm(256)
        self.readout = nn.Sequential(
            nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, self.muscles)
        )

    def record(self):
        return dict(
            super().record(), local_only=self.local_only, use_action=self.use_action
        )

    @classmethod
    def restore(cls, record):
        model = super().restore(record)
        model.local_only = bool(record["local_only"])
        model.use_action = bool(record.get("use_action", True))
        return model

    def encode(self, x, ctx, previous_state, previous_action, known):
        if not self.use_action:
            previous_action = torch.zeros_like(previous_action)
        z = (x - self.center) / self.scale
        dx = (x - previous_state) / self.scale
        a, b = z.split((self.pose_dim, self.muscles), -1)
        da, db = dx.split((self.pose_dim, self.muscles), -1)
        return torch.cat(
            (
                ctx[0].expand(*x.shape[:-1], -1),
                self.motion(torch.cat((a, da), -1)),
                self.activation(torch.cat((b, db), -1)),
                self.previous(torch.cat((previous_action, known), -1)),
            ),
            -1,
        )

    def transform(self, tokens):
        idx = torch.arange(len(tokens), device=tokens.device)
        delta = idx[:, None] - idx[None, :]
        h = tokens
        for block in self.layers:
            h = block(h, delta, self.local_only)
        return self.output_norm(h)

    def replay_window(self, state, context, executed, start, stop):
        """Re-encode finite history with *current* parameters. No stale caches."""
        if not 0 <= start < stop <= len(state) or executed.shape != (
            len(state),
            state.shape[1],
            self.muscles,
        ):
            raise ValueError("Expected aligned time-major states and issued commands")
        first = max(0, start - (0 if self.local_only else self.window - 1))
        x = state[first:stop]
        known = x.new_ones(*x.shape[:-1], 1)
        if first:
            previous = state[first - 1 : stop - 1]
            action = executed[first - 1 : stop - 1]
        else:
            previous = torch.cat([x[:1], x[:-1]])
            action = torch.cat(
                [
                    executed.new_zeros(1, len(state[0]), self.muscles),
                    executed[: stop - 1],
                ]
            )
            known[0] = 0
        tokens = self.encode(x, context, previous, action.detach().to(x), known)
        h = self.transform(tokens)[start - first :]
        return self.readout(h).sigmoid(), h

    def sequence(self, state, context, *, executed):
        return self.replay_window(state, context, executed, 0, len(state))

    def advance(self, state, ctx, memory=None, noise=None):
        """Observe, predict, apply optional exploration and cache the applied control."""
        if memory is None:
            prev = state
            u = state.new_zeros(len(state), self.muscles)
            known = state.new_zeros(len(state), 1)
        else:
            prev = memory.state
            u = memory.executed
            known = state.new_ones(len(state), 1)
        token = self.encode(state, ctx, prev, u, known).unsqueeze(0)
        if memory is not None and not self.local_only:
            token = torch.cat((memory.tokens[-(self.window - 1) :], token))
        h = self.transform(token)[-1]
        mean = self.readout(h).sigmoid()
        issued = mean if noise is None else (mean + noise).clamp(0, 1)
        return mean, issued, History(state, issued.to(state), token), h

    def forward(self, state, context, memory=None):
        mean, _, cache, _ = self.advance(state, context, memory)
        return mean, cache
