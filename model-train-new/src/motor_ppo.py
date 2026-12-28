"""Compatibility surface for the 354-channel PPO scripts."""

from functools import partial

from motionlab.models import MusclePolicy, fit_origin, initial_shift
from motionlab.tasks import squat
from motionlab.training.ppo import (
    LayerwiseAdam,
    advantages,
    optimize,
    replay,
    surrogate,
    trainable,
)
from motionlab.training.sampling import Rollout
from motionlab.training.sampling import collect as _collect

__all__ = [
    "LayerwiseAdam",
    "MusclePolicy",
    "Rollout",
    "advantages",
    "collect",
    "fit_origin",
    "initial_shift",
    "optimize",
    "replay",
    "surrogate",
    "trainable",
]


collect = partial(_collect, task=squat)
