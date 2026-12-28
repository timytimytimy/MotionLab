"""Compatibility exports. The canonical CLI is train.py."""

from motionlab.data.artifacts import save, sha
from motionlab.data.teacher import teach
from motionlab.evaluation.panels import (
    _validate,
    validate,
    validation_cases,
    validation_partition,
)
from motionlab.experiments.checkpoints import extension
from motionlab.experiments.cli import main
from motionlab.experiments.runner import run
from motionlab.experiments.runtime import (
    baseline,
    geometric_exclusions,
    normalize,
    prepare,
    worlds,
)
from motionlab.infra.layout import layout, tiled_layout
from motionlab.tasks.squat import describe
from motionlab.training.student import expand

__all__ = [
    "_validate",
    "baseline",
    "describe",
    "expand",
    "extension",
    "geometric_exclusions",
    "layout",
    "main",
    "normalize",
    "prepare",
    "run",
    "save",
    "sha",
    "teach",
    "tiled_layout",
    "validate",
    "validation_cases",
    "validation_partition",
    "worlds",
]


if __name__ == "__main__":
    main()
