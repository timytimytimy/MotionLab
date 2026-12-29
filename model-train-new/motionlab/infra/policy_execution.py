"""Tile actor-critic evaluation without moving environment state or probability laws.

The optimizer always owns the CPU policy. A Metal replica only evaluates the
unmodified heads. No parameter is copied back from the replica, only gradients.
"""

from copy import deepcopy

import torch


class HeadExecution:
    def __init__(self, policy, device, tile, *, metal_attention=False):
        self.master = policy
        self.device = torch.device(device)
        self.tile = tile
        if tile < 1 or self.device.type not in ("cpu", "mps"):
            raise ValueError("Expected a positive tile on CPU or Metal")
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Metal was requested but is unavailable")
        if any(p.device.type != "cpu" for p in self.master.parameters()):
            raise ValueError("The canonical policy and probability law belong on CPU")
        self.net = (
            policy if self.device.type == "cpu" else deepcopy(policy).to(self.device)
        )
        if metal_attention:
            if self.net is self.master:
                raise ValueError("Metal attention requires an MPS replica")
            from motionlab.infra.metal_attention import install

            install(self.net)

    def sync(self):
        if self.net is not self.master:
            self.net.load_state_dict(self.master.state_dict())

    def zero(self):
        self.net.zero_grad(set_to_none=True)

    @torch.no_grad()
    def merge(self):
        if self.net is self.master:
            return
        for (key, p), (other, q) in zip(
            self.master.named_parameters(), self.net.named_parameters(), strict=True
        ):
            if key != other:
                raise ValueError("Mismatched parameter order")
            if q.grad is not None:
                # Some probability parameters are used directly on the CPU.
                if p.grad is None:
                    p.grad = q.grad.cpu()
                else:
                    p.grad.add_(q.grad.cpu())

    def __call__(self, frames, attrs):
        if not 0 < len(frames) <= self.tile or len(frames) != len(attrs):
            raise ValueError("Expected one nonempty policy tile")
        # A fixed Metal tile avoids graph recompiles as the active set shrinks.
        size = len(frames)
        if size < self.tile and self.net is not self.master:

            def pad(x):
                return torch.cat((x, x[:1].expand(self.tile - size, *x.shape[1:])), 0)

            frames, attrs = pad(frames), pad(attrs)
        values = self.net.heads_with_motor(
            frames.to(self.device), attrs.to(self.device)
        )
        return tuple(v[:size].cpu() for v in values)

    def active(self, mask):
        # BodyTransformer may split an online batch into several pieces.
        cursor = 0

        def forward(frames, attrs):
            nonlocal cursor
            used = mask[cursor : cursor + len(frames)]
            cursor += len(frames)
            indices = used.nonzero().flatten()
            actuator = self.master.actor.muscles
            features = getattr(
                self.master, "motor_shape", (actuator, self.master.actor.memory_size)
            )
            output = tuple(
                frames.new_zeros(len(frames), *shape)
                for shape in ((actuator,), (actuator,), (), features)
            )
            if len(indices):
                for ids in indices.split(self.tile):
                    values = self(frames[ids], attrs[ids])
                    for dest, value in zip(output, values, strict=True):
                        dest[ids] = value
            return output

        return forward
