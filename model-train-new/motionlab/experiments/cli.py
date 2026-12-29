"""MotionLab 354-channel workflow. Preserve all historical training command arguments."""

import argparse
import json
import sys
from pathlib import Path

from motionlab.data.cohort import labels
from motionlab.evaluation.evidence import clean_results, training_baseline
from motionlab.experiments.checkpoints import extension
from motionlab.experiments.runner import run
from motionlab.experiments.settings import TRAIN
from motionlab.experiments.runtime import (
    NATIVE_BATCH,
    NATIVE_WORKERS,
    baseline,
    fast_argument,
    native_argument,
    ppo_weights,
    prepare,
    verified_native,
)
from motionlab.experiments.study import arguments as phase_arguments
from motionlab.experiments.study import study
from motionlab.evaluation.panels import evaluate_panel, validate
from motionlab.evaluation.panels import panel as panel_cases
from motionlab.data.student_data import audit_arguments, run_audit


def main(argv=None, *, training_options=None):
    from motionlab.experiments import pipeline as native_eval_pipeline

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "native-eval":
        from motionlab.evaluation.native_eval import main as native

        return native(argv[1:])
    if argv and argv[0] == "native-check":
        from motionlab.evaluation.native_eval_check import main as compare_native

        return compare_native(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
    from motionlab.experiments.scratch import arguments as scratch_arguments

    scratch_arguments(
        subs.add_parser("scratch", help="Train a new muscle actor without a checkpoint")
    )
    from motionlab.experiments.guided import arguments as guided_arguments

    guided_arguments(
        subs.add_parser("guided", help="Muscle policy search with state scoring")
    )
    subs.add_parser("native-eval", help="Independent native service or one-shot panel")
    subs.add_parser("native-check", help="Compare all non-timing fields of native CSVs")
    native_eval_pipeline.parser(
        subs.add_parser(
            "benchmark",
            help="Repeat the frozen PPO throughput study with native checks",
        )
    )
    phase_arguments(subs.add_parser("phase", help="Run matched PPO comparisons"))
    from motionlab.experiments.atg_preview import arguments as reference_arguments

    reference_arguments(
        subs.add_parser("reference", help="Preview Web squat references on MyoFullBody")
    )
    from motionlab.experiments.reference_library import arguments as library_arguments

    library_arguments(
        subs.add_parser(
            "library", help="Generate or resume a screened Web reference dataset"
        )
    )
    from motionlab.experiments.tracking import arguments as tracking_arguments

    tracking_arguments(
        subs.add_parser("track", help="Check or train a fresh target-conditioned expert")
    )
    teacher = subs.add_parser("teach")
    teacher.add_argument("web", type=Path)
    teacher.add_argument("root", type=Path)
    teacher.add_argument("--width", type=int, choices=(270, 350), required=True)
    teacher.add_argument("--after", type=int, default=64)
    teacher.add_argument("--count", type=int, default=256)
    teacher.add_argument("--workers", type=int, default=1)
    teacher.add_argument("--index", type=int, default=0)
    teacher.add_argument("--threads", type=int, default=2)
    add = subs.add_parser("expand")
    add.add_argument("student", type=Path)
    add.add_argument("web", type=Path)
    add.add_argument("output", type=Path)
    add.add_argument("examples", type=Path, nargs="*")
    add.add_argument(
        "--previous", type=Path, help="Check every prior supervised source"
    )
    add.add_argument("--data-root", type=Path, default=Path("."))
    add.add_argument("--cache", type=Path)
    zero = subs.add_parser("baseline")
    zero.add_argument("student", type=Path)
    zero.add_argument("web", type=Path)
    zero.add_argument("output", type=Path)
    zero.add_argument("--cache", type=Path)
    cache = subs.add_parser("prepare")
    cache.add_argument("web", type=Path)
    cache.add_argument("cache", type=Path)
    cache.add_argument("--count", type=int, default=1024)
    cache.add_argument("--workers", type=int, default=1)
    cache.add_argument("--index", type=int, default=0)
    train = subs.add_parser("train")
    train.add_argument("student", type=Path)
    train.add_argument("web", type=Path)
    train.add_argument("out", type=Path)
    train.add_argument("--count", type=int, default=TRAIN["count"])
    train.add_argument("--geometry", type=Path, help="Pre-training reachability CSV")
    train.set_defaults(excluded=[], geometry_sha256=None)
    train.add_argument("--pairs", type=int, default=TRAIN["pairs"])
    train.add_argument(
        "--tile-pairs",
        type=int,
        help="Group consecutive base batches with fixed body assignments",
    )
    train.add_argument("--updates", type=int, default=TRAIN["updates"])
    train.add_argument("--seed", type=int, default=TRAIN["seed"])
    train.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    train.add_argument("--threads", type=int, default=TRAIN["threads"])
    train.add_argument("--lr", type=float, default=TRAIN["lr"])
    train.add_argument(
        "--layerwise", action="store_true", help="Use LAMB with --lr as relative step"
    )
    train.add_argument("--sigma", type=float, default=TRAIN["sigma"])
    train.add_argument("--max-kl", type=float, default=TRAIN["max_kl"])
    train.add_argument("--error", type=float, default=TRAIN["error"])
    train.add_argument("--device", default=TRAIN["device"])
    fast_argument(train)
    normalize_mode = train.add_mutually_exclusive_group()
    normalize_mode.add_argument("--relative", action="store_true")
    normalize_mode.add_argument("--recenter", action="store_true")
    train.add_argument("--context-only", action="store_true")
    termination = train.add_mutually_exclusive_group()
    termination.add_argument("--recover-limits", action="store_true")
    termination.add_argument(
        "--slots",
        type=int,
        help="Fewer active Warp worlds than attempts, refill after terminal decisions",
    )
    train.add_argument(
        "--dynamics-only",
        action="store_true",
        help="Warp 3.16 training path without drawing-only tendon exports",
    )
    train.add_argument(
        "--parallel-paths",
        action="store_true",
        help="Compute sparse tendon Jacobians with the compiled path schedule",
    )
    train.add_argument(
        "--fused-mass",
        action="store_true",
        help="Use the CUDA sparse mass solve with double accumulation",
    )
    termination.add_argument(
        "--compact",
        action="store_true",
        help="Retire strict terminal worlds while preserving PPO pairs",
    )
    train.add_argument("--cache", type=Path)
    train.add_argument("--save-every", type=int, default=TRAIN["save_every"])
    train.add_argument("--optimizer", action="store_true")
    train.add_argument("--resume", type=Path)
    train.add_argument("--warm", type=Path)
    train.add_argument("--keep", type=int, nargs="*", default=[])
    extend = subs.add_parser("extend")
    extend.add_argument("out", type=Path)
    extend.add_argument("--more", type=int, required=True)
    extend.add_argument("--student", type=Path, default=Path("student.pt"))
    extend.add_argument("--web", type=Path, default=Path("web"))
    extend.add_argument("--checkpoint", type=Path, default=Path("resume.pt"))
    extend.add_argument("--cache", type=Path, default=Path("reset"))
    check = subs.add_parser("validate")
    check.add_argument("web", type=Path)
    check.add_argument("out", type=Path)
    check.add_argument(
        "split",
        choices=(
            "anchor",
            "train64",
            "train256",
            "train_broad",
            "historical",
            "dev",
            "blind",
            "blind_broad",
            "blind_extreme",
        ),
    )
    check.add_argument("--workers", type=int, default=1)
    check.add_argument(
        "--model", nargs=2, metavar=("NAME", "PATH"), action="append", required=True
    )
    panel = subs.add_parser(
        "panel", help="Compare models with matched training histories"
    )
    panel.add_argument("web", type=Path)
    panel.add_argument(
        "split", choices=("axes", "other", "transfer", "development", "inner")
    )
    panel.add_argument("out", type=Path)
    panel.add_argument("--workers", type=int)
    panel.add_argument("--model", nargs=2, action="append", required=True)
    native_argument(panel)
    panel.add_argument("--cache", type=Path)
    panel.add_argument("--history", type=Path)
    panel.add_argument("--batch-size", type=int)
    review = subs.add_parser(
        "compare", help="Check a complete clean panel against the 256-case Student"
    )
    review.add_argument("baseline", type=Path)
    review.add_argument("results", type=Path)
    review.add_argument("split", choices=("inner", "development", "transfer"))
    review.add_argument("--policy", action="append", required=True)
    p = subs.add_parser(
        "transfer", help="Refit the Student body encoder or measured feedback"
    )
    p.add_argument("student", type=Path)
    p.add_argument("web", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, default=Path("reset"))
    p.add_argument("--smooth", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p = subs.add_parser(
        "harvest",
        help="Nominate training successes, replay independently and admit verified examples",
    )
    p.add_argument("web", type=Path)
    p.add_argument("nominal", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--source", nargs=3, action="append", required=True, dest="sources")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--count",
        type=int,
        choices=(256, 304, 512),
        default=256,
        help="Training conditions including up to 48 or 256 extension cases",
    )
    p.add_argument(
        "--preview",
        action="store_true",
        help="Show candidates only. No replay, output or new labels.",
    )
    audit = subs.add_parser(
        "audit", help="Verify the cumulative Student ledger and measured feedback"
    )
    audit_arguments(audit)
    group = subs.add_parser(
        "batch", help="Run independent jobs with CPU, GPU and storage reservations"
    )
    group.add_argument("plan", type=Path)
    group.add_argument("out", type=Path)
    opts = parser.parse_args(argv)
    if opts.task == "track":
        from motionlab.experiments.tracking import execute as track

        return track(opts)
    if opts.task == "library":
        from motionlab.experiments.reference_library import generate as build_library

        return build_library(opts)
    if opts.task == "reference":
        from motionlab.experiments.atg_preview import generate

        return generate(opts)
    if opts.task == "batch":
        from motionlab.experiments.parallel import batch

        return batch(opts)
    if opts.task == "guided":
        from motionlab.experiments.guided import run as guided

        return guided(opts)
    if opts.task == "scratch":
        from motionlab.experiments.scratch import run as fresh

        return fresh(opts)
    if opts.task == "benchmark":
        return native_eval_pipeline.main(opts)
    if opts.task == "audit":
        return run_audit(audit, opts)
    if opts.task == "transfer":
        from motionlab.training.transfer import fit

        return fit(**{k: v for k, v in vars(opts).items() if k != "task"})
    if opts.task == "harvest":
        from motionlab.data.visits import harvest

        return harvest(**{k: v for k, v in vars(opts).items() if k != "task"})
    if opts.task == "compare":
        baseline_result = training_baseline(opts.baseline)
        groups = clean_results(
            opts.results, labels(panel_cases(opts.split)), opts.policy
        )
        for label, result in groups.items():
            print(
                json.dumps(
                    dict(
                        policy=label,
                        **result.compare(baseline_result),
                        additional_successes=len(result.passed - baseline_result.cases),
                        additional_cases=len(result.cases - baseline_result.cases),
                    )
                )
            )
        return
    if opts.task == "phase":
        return study(opts)
    if opts.task == "panel":
        weights = [(name, Path(f)) for name, f in opts.model]
        auto = opts.fast_native is None and verified_native() and ppo_weights(weights)
        if opts.fast_native or auto:
            from motionlab.evaluation.native_eval import fast_panel
            from motionlab.evaluation.native_eval_batches import InferenceMismatch

            try:
                return fast_panel(
                    opts.web,
                    weights,
                    opts.split,
                    opts.out,
                    NATIVE_WORKERS if opts.workers is None else opts.workers,
                    cache=opts.cache,
                    history=opts.history,
                    batch_size=NATIVE_BATCH
                    if opts.batch_size is None
                    else opts.batch_size,
                )
            except InferenceMismatch as exc:
                if not auto or opts.out.exists():
                    raise
                print(
                    "Native inference mismatch, repeating scalar panel",
                    exc,
                    file=sys.stderr,
                )
        elif any(
            value is not None for value in (opts.cache, opts.history, opts.batch_size)
        ):
            panel.error("--cache, --history and --batch-size require --fast-native")
        return evaluate_panel(
            opts.web,
            weights,
            opts.split,
            opts.out,
            4 if opts.workers is None else opts.workers,
        )
    if opts.task == "teach":
        from motionlab.data.teacher import teach

        teach(opts)
    elif opts.task == "expand":
        from motionlab.training.student import expand

        previous = json.loads(opts.previous.read_text()) if opts.previous else None
        expand(
            opts.student,
            opts.web,
            opts.output,
            opts.examples,
            opts.cache,
            previous=previous,
            data_root=opts.data_root,
        )
    elif opts.task == "baseline":
        baseline(opts.student, opts.web, opts.output, opts.cache)
    elif opts.task == "prepare":
        prepare(opts)
    elif opts.task == "train":
        run(opts, **(training_options or {}))
    elif opts.task == "extend":
        run(
            extension(
                opts.student, opts.web, opts.checkpoint, opts.out, opts.cache, opts.more
            )
        )
    else:
        validate(
            [(n, Path(p)) for n, p in opts.model],
            opts.web,
            opts.out,
            opts.split,
            opts.workers,
        )
