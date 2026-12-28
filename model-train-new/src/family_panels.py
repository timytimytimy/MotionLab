"""Paired native from-stand panels. Training, development and closed test are distinct."""

import argparse
from pathlib import Path

from motionlab.panels import evaluate_panel as evaluate
from motionlab.panels import panel, run_part

__all__ = ["panel", "run_part"]

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("web", type=Path)
    cli.add_argument(
        "split", choices=("axes", "other", "transfer", "development", "inner")
    )
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", default=4, type=int)
    cli.add_argument("--model", nargs=2, action="append", required=True)
    args = cli.parse_args()
    evaluate(
        args.web,
        [(name, Path(f)) for name, f in args.model],
        args.split,
        args.out,
        args.workers,
    )
