"""Run an archived command with its original arguments, from the project root."""

import argparse
import runpy
import sys
from pathlib import Path

MOVED = {
    "data": "motionlab.data.web",
    "deep_audit": "motionlab.evaluation.replay",
    "deep_feedback": "motionlab.data.feedback",
    "deep_reference": "motionlab.data.reference",
    "deep_search": "motionlab.data.search",
    "deep_visits": "motionlab.data.corrections",
    "family_cohort": "motionlab.data.cohort",
    "native_eval": "motionlab.evaluation.native_eval",
    "native_eval_check": "motionlab.evaluation.native_eval_check",
    "native_eval_pipeline": "motionlab.experiments.pipeline",
    "student_data": "motionlab.data.student_data",
}


def main(argv):
    parser = argparse.ArgumentParser(
        prog="python -m motionlab.experiments.studies",
        description=__doc__,
        epilog="Example: python -m motionlab.experiments.studies family_scale --help",
    )
    parser.add_argument("script", help="Former module name with or without .py")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    name = Path(opts.script).name.removesuffix(".py")
    if not name.isidentifier() or name.startswith("_") or name.startswith("test_"):
        parser.error("Invalid archived command")
    module = MOVED.get(name)
    if module is None:
        candidates = [
            file
            for file in Path(__file__).parent.glob(f"*/{name}.py")
            if not file.parent.name.startswith("_")
        ]
        if len(candidates) != 1:
            parser.error(f"Unknown or ambiguous historical command {name}")
        module = f"{__package__}.{candidates[0].parent.name}.{name}"
    before = sys.argv
    try:
        sys.argv = [name + ".py", *opts.args]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = before


if __name__ == "__main__":
    main(sys.argv[1:])
