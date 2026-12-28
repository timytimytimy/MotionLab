"""Compatibility entry for train.py transfer."""

from motionlab.training.transfer import (
    add_feedback,
    body_errors,
    fit,
    interpolation_matrix,
    response_directions,
    smooth_encoder,
)

__all__ = [
    "add_feedback",
    "body_errors",
    "fit",
    "interpolation_matrix",
    "response_directions",
    "smooth_encoder",
]
if __name__ == "__main__":
    import sys

    from motionlab.experiments.cli import main

    main(["transfer", *sys.argv[1:]])
