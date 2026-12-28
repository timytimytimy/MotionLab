"""One-repetition training and from-standing evaluation across physiques.

Each directory represents one condition. Parallel jobs can independently
generate full examples. One learner consumes their verified results. Validation
loads only the checkpoint and initial states, never the training rollouts.
"""

import argparse
from pathlib import Path

import torch

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape, build
from motionlab.data.artifacts import store
from motionlab.data.examples import attach, provenance, subject
from motionlab.data.teacher import audit, generate, probe, visits
from motionlab.evaluation import evaluate_set, result, simulate
from motionlab.experiments.studies.body_transfer.historical import (
    compare,
    verify_parent,
)
from motionlab.models import FamilyMotor
from motionlab.models.policies import load_policy
from motionlab.training.student import learn

__all__ = [
    "attach",
    "audit",
    "build",
    "compare",
    "evaluate",
    "evaluate_set",
    "generate",
    "key",
    "learn",
    "load_policy",
    "probe",
    "provenance",
    "result",
    "simulate",
    "store",
    "subject",
    "verify_parent",
    "visits",
]


def evaluate(
    weights,
    web,
    output,
    widths,
    shape,
    seeds=(),
    sigma=0.0015,
    flat=False,
    held=False,
    save=False,
    shared_feedback=False,
):
    net, cfg = load_policy(weights)
    net.eval().requires_grad_(False)
    if shared_feedback:
        if not isinstance(net, FamilyMotor) or net.response_context is None or flat:
            raise ValueError(
                "Use a conditioned Student for the shared feedback control"
            )
        net.response_context.zero_()
    return evaluate_set(
        [("", net)],
        cfg,
        web,
        output,
        [(Shape(*shape), widths)],
        seeds,
        sigma,
        flat=flat,
        held=held,
        save=save,
        shared_feedback=shared_feedback,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    task = p.add_subparsers(dest="mode", required=True)
    gen = task.add_parser("generate")
    gen.add_argument("web", type=Path)
    gen.add_argument("root", type=Path)
    gen.add_argument("--threads", type=int, default=4)
    gen.add_argument("--return-state", action="store_true")
    gen.add_argument("--measure", action="store_true")
    gen.add_argument(
        "--task", choices=("none", "depth", "hips", "both"), default="none"
    )
    gen.add_argument("--inward", action="store_true")
    fit_p = task.add_parser("learn")
    for name in ("weights", "start", "output"):
        fit_p.add_argument(name, type=Path)
    fit_p.add_argument("examples", nargs="+", type=Path)
    fit_p.add_argument("--probes", nargs="+", type=Path, default=[])
    fit_p.add_argument("--device", default="cpu")
    fit_p.add_argument("--adapt-memory", action="store_true")
    fit_p.add_argument("--adapt-response", action="store_true")
    fit_p.add_argument("--hinges", action="store_true")
    fit_p.add_argument("--response-hinges", action="store_true")
    fit_p.add_argument("--seed", type=int, default=7)
    check = task.add_parser("evaluate")
    match = task.add_parser("compare")
    for name in ("weights", "web", "output"):
        match.add_argument(name, type=Path)
    match.add_argument("actors", nargs="+", type=Path)
    for name in ("weights", "web", "output"):
        check.add_argument(name, type=Path)
    for cmd in (gen, check, match):
        cmd.add_argument("--widths", nargs="+", type=int, required=cmd is not match)
        cmd.add_argument(
            "--shape",
            nargs=3,
            type=float,
            default=(1, 1, 1),
            metavar=("FEMUR", "TIBIA", "LUMBAR"),
        )
    for cmd in (check, match):
        cmd.add_argument("--held", action="store_true")
        cmd.add_argument("--seeds", nargs="+", type=int, default=[])
        cmd.add_argument("--sigma", type=float, default=0.0015)
    check.add_argument("--flat", action="store_true")
    check.add_argument("--shared-feedback", action="store_true")
    check.add_argument("--save", action="store_true")
    visit = task.add_parser("visits")
    visit.add_argument("student", type=Path)
    visit.add_argument("examples", nargs="+", type=Path)
    visit.add_argument("--threads", type=int, default=4)
    visit.add_argument("--lanes", type=int, default=64)
    visit.add_argument("--seed", type=int, default=1239)
    visit.add_argument("--inward", action="store_true")
    visit.add_argument("--low", type=float, default=0.0001)
    visit.add_argument("--high", type=float, default=0.002)
    kwargs = vars(p.parse_args())
    {
        "generate": generate,
        "learn": learn,
        "evaluate": evaluate,
        "compare": compare,
        "visits": visits,
    }[kwargs.pop("mode")](**kwargs)
