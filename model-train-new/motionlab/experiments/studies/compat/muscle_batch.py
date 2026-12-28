"""Compatibility imports for the original single-repetition simulation API."""

from motionlab.body.anatomy import Anatomy
from motionlab.infra.native import NativeWorld, backend
from motionlab.tasks.squat import (
    control_intact,
    credit,
    limit_scales,
    recovered_ticks,
    strict_terminal,
    substep_clearance,
)

__all__ = [
    "Anatomy",
    "NativeWorld",
    "backend",
    "control_intact",
    "credit",
    "limit_scales",
    "recovered_ticks",
    "strict_terminal",
    "substep_clearance",
]
