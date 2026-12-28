"""Compatibility entry. Experiment 52 uses the strict squat terminal rule."""

from motionlab.infra.compact import CompactWorld as _CompactWorld
from motionlab.infra.compact import _WarpBuckets
from motionlab.tasks.squat import strict_terminal

__all__ = ["CompactWorld", "_WarpBuckets"]


class CompactWorld(_CompactWorld):
    def __init__(self, world, *, terminal=strict_terminal):
        super().__init__(world, terminal=terminal)
