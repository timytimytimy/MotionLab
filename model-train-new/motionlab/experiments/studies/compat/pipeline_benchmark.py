"""Compatibility CLI for the original one-group benchmark and file layout."""

from motionlab.experiments.benchmark import (
    AuditStream,
    service,
    verified_rows,
    workload,
)
from motionlab.experiments.pipeline import main as series
from motionlab.experiments.pipeline import parser

__all__ = ["AuditStream", "main", "service", "verified_rows", "workload"]


def main(args):
    # Preserve the old Python API when passed a pre-series Namespace.
    opts = parser(single=True).parse_args([str(args.out)])
    vars(opts).update(vars(args))
    return series(opts, single=True)


if __name__ == "__main__":
    main(parser(single=True).parse_args())
