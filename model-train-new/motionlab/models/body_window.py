"""Causal body windows shared by tracking actors. No network or exploration policy."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from motionlab.body.token_layout import CONDITIONS

WINDOW = 5


class BodyHistory(NamedTuple):
    frames: torch.Tensor
    issued: torch.Tensor
    peak: torch.Tensor


class BodyWindow(nn.Module):
    """Both online history and PPO replay use exactly the same prior commands."""

    window = WINDOW

    def _register_inputs(self, layout, center, scale, body_center, body_scale):
        self.register_buffer("index", torch.tensor(layout.indices, dtype=torch.long))
        for name, x, length, default in (
            ("center", center, len(layout.indices), 0.0),
            ("scale", scale, len(layout.indices), 1.0),
            ("body_center", body_center, len(CONDITIONS), 0.0),
            ("body_scale", body_scale, len(CONDITIONS), 1.0),
        ):
            a = (
                torch.full((length,), default)
                if x is None
                else torch.as_tensor(x).detach().cpu().float().clone()
            )
            if (
                a.shape != (length,)
                or not torch.isfinite(a).all()
                or ("scale" in name and (a <= 0).any())
            ):
                raise ValueError("Invalid normalization " + name)
            self.register_buffer(name, a)

    def tracking(self, context, target, *, peak=None):
        """One target per lane (or per sample and lane for exact PPO replay).

        Do not put the goal in history. Only observations and executed actions
        persist. A mid-clip reset may supply the peak before the initial observation.
        """
        condition, height = context
        shape = self.config.get("target_shape")
        if (
            not shape
            or target.ndim not in (3, 4)
            or target.shape[-3:] != (len(height), *shape)
        ):
            raise ValueError("Mismatch between goal and tracking architecture")
        if peak is None:
            peak = torch.zeros_like(height)
        if peak.shape != height.shape:
            raise ValueError("One previous peak per lane")
        if target.ndim == 4:
            condition = condition.expand(len(target), -1, -1)
        attrs = torch.cat((condition, target.flatten(-2).to(condition)), -1)
        return attrs, height, peak.to(height)

    def select(self, state):
        if self.tokens.rich:
            if state.shape[-1] != self.tokens.sensors:
                raise ValueError("Full input requires BodySensors.observe")
            return state.to(self.center)
        return state.index_select(-1, self.index).to(self.center)

    def _height(self, x):
        # The compact 429-channel selection has no COM. Use root displacement
        # there. The full profile measures subtree COM height.
        z = self.tokens.primary + 3 * self.muscles + 2 if self.tokens.rich else 2
        return x[..., z : z + 1]

    def context(self, condition, initial):
        c = condition.to(self.center)
        if (
            initial.ndim != 2
            or initial.shape[1] != self.tokens.sensors
            or c.shape != (len(initial), self.tokens.conditions)
        ):
            raise ValueError("Wrong body condition or selected observation width")
        attrs = (c[:, :6] - self.body_center) / self.body_scale
        if self.tokens.rich:
            attrs = torch.cat([attrs, c[:, 6:-1], c[:, -1:] / 100.0], dim=-1)
        return attrs, self._height(initial.to(self.center)).clone()

    def _frames(self, state, previous, known, depth, peak):
        x = state[..., : len(self.index)]
        z = (x - self.center) / self.scale
        q = slice(7, 7 + self.tokens.j)
        z = torch.cat(
            (z[..., :7], x[..., q], z[..., q.stop :], state[..., len(self.index) :]), -1
        )
        if not self.config["use_action"]:
            previous = torch.zeros_like(previous)
            known = torch.zeros_like(known)
        return torch.cat((z, previous, depth, peak, torch.ones_like(known), known), -1)

    def _apply_windows(self, windows, condition, fn):
        # Tile the time x lane dimension, *never* the attention axis. Recompute
        # tile activations on backward to keep long multi-body batches bounded.
        t, b = windows.shape[:2]
        frames = windows.flatten(0, 1)
        attrs = condition.expand(t, -1, -1).flatten(0, 1)
        limit = self.config["max_frames"]
        chunks = []
        for i in range(0, t * b, limit):
            args = frames[i : i + limit], attrs[i : i + limit]
            if torch.is_grad_enabled() and t * b > limit:
                chunks.append(
                    checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
                )
            else:
                chunks.append(fn(*args))
        return tuple(
            torch.cat(z, 0).unflatten(0, (t, b)) for z in zip(*chunks, strict=True)
        )

    def _replay(self, state, context, executed, start, stop, fn, *, live=None):
        if (
            state.ndim != 3
            or state.shape[-1] != self.tokens.sensors
            or executed.shape != (*state.shape[:2], self.muscles)
            or not 0 <= start < stop <= len(state)
        ):
            raise ValueError("Expected full causal state and issued command sequences")
        condition, height, *prior = context
        if "target_shape" in self.config:
            if condition.ndim != 3 or condition.shape[:2] != state.shape[:2]:
                raise ValueError("Replay needs a matching sequence of goals")
            condition = condition[start:stop]
        span = (WINDOW - 1) * self.history_stride
        first = max(0, start - span)
        x = state[first:stop].to(self.center)
        depth = height - self._height(state[:stop]).to(self.center)
        peak = depth.clamp_min(0).cummax(0).values[first:]
        if prior:
            peak = torch.maximum(peak, prior[0])
        prev = executed[max(0, first - 1) : stop - 1].detach().to(self.center)
        known = x.new_ones((*x.shape[:2], 1))
        if first == 0:
            prev = F.pad(prev, (0, 0, 0, 0, 1, 0))
            known[0] = 0
        frames = self._frames(x, prev, known, depth[first:], peak)
        prefix = span - (start - first)
        padded = F.pad(frames, (0, 0, 0, 0, prefix, 0))
        windows = padded.unfold(0, span + 1, 1)[..., :: self.history_stride].transpose(
            -1, -2
        )
        if live is not None:
            # Build each causal window before dropping padding. Never join
            # histories across lanes or spend attention on terminated suffixes.
            attrs = condition.expand(*windows.shape[:2], -1)
            outputs = self._apply_windows(windows[live][None], attrs[live][None], fn)
            packed = []
            for z in outputs:
                result = z.new_zeros(*live.shape, *z.shape[2:])
                result[live] = z[0]
                packed.append(result)
            return tuple(packed)
        return self._apply_windows(windows, condition, fn)

    def _online(self, state, context, memory, fn):
        condition, height, *prior = context
        if condition.ndim != 2:
            raise ValueError("Online inference needs one current goal at a time")
        x = state.to(self.center)
        depth = height - self._height(x)
        if memory is None:
            previous = x.new_zeros((len(x), self.muscles))
            known = torch.zeros_like(depth)
            peak = depth.clamp_min(0)
            if prior:
                peak = torch.maximum(peak, prior[0])
        else:
            previous = memory.issued
            known = torch.ones_like(depth)
            peak = torch.maximum(memory.peak, depth)
        frame = self._frames(x, previous, known, depth, peak)
        old = (
            frame.new_zeros(((WINDOW - 1) * self.history_stride, *frame.shape))
            if memory is None
            else memory.frames
        )
        frames = torch.cat((old, frame[None]), 0)
        history = frames[:: self.history_stride].transpose(0, 1)[None]
        values = self._apply_windows(history, condition, fn)
        return tuple(v[0] for v in values), frames[1:], peak
