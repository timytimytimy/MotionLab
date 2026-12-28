"""Compatibility entry for the matched study. Use train.py phase for new runs."""

from motionlab.experiments.study import main, study
from motionlab.tasks.squat import temporal_credit, terminal
from motionlab.training.objective import ARMS, Objective, attach, normalize_pairs

__all__ = [
    "ARMS",
    "Objective",
    "attach",
    "main",
    "normalize_pairs",
    "study",
    "temporal_credit",
    "terminal",
]


if __name__ == "__main__":
    main()
