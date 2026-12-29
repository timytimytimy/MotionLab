"""Policy-independent device-resident sequences and batched execution.

Always preserve time order within a trajectory. Index the batch dimension
only. No host sync, optimizer, precision override or task rule in this layer.
"""

import torch


class SequencePool:
    def __init__(self, state, initial, condition, command, active):
        if state.ndim != 3 or command.ndim != 3 or active.dtype != torch.bool:
            raise ValueError("Expected time-major state, command and boolean mask")
        if (
            state.shape[:2] != command.shape[:2]
            or active.shape != state.shape[:2]
            or initial.shape != state.shape[1:]
            or len(condition) != len(initial)
            or not active.any(0).all()
        ):
            raise ValueError("Mismatched sequences or empty episode")
        self.tensors = (state, initial, condition, command, active)
        self.device = state.device
        if len({x.device for x in self.tensors}) != 1:
            raise ValueError("A sequence must reside on one device")
        self.count = len(initial)

    def select(self, indices):
        if indices.ndim != 1 or indices.device != self.device:
            raise ValueError("Expected device-side episode indices")
        return tuple(
            x.index_select(d, indices)
            for d, x in zip((1, 0, 0, 1, 1), self.tensors, strict=True)
        )


def recurrent_call(actor, state, context, memory, *, vectorized=True):
    """A network may offer a fused causal forward, with a per-step fallback."""
    if vectorized and hasattr(actor, "sequence"):
        return actor.sequence(state, context, memory)
    values, history = [], []
    for obs in state:
        pred, memory = actor(obs, context, memory)
        values.append(pred)
        history.append(memory)
    return torch.stack(values), torch.stack(history)
