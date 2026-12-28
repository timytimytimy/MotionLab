"""Paired native from-stand panels. Training, development and closed test are distinct."""

import sys

from motionlab.evaluation.panels import evaluate_panel as evaluate
from motionlab.evaluation.panels import panel, run_part

__all__ = ["evaluate", "panel", "run_part"]

if __name__ == "__main__":
    from motionlab.experiments.cli import main

    main(["panel", *sys.argv[1:]])
