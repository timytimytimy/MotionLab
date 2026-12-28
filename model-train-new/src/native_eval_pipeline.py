"""Consecutive, independently initialized repetitions of the frozen GPU benchmark.

Keep a single native service and a single set of GPU worlds. Never feed an
audit score or a previous policy back into the learner. Both file layouts use the same
world factory, runner, service handoff and result validation.
"""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import torch

from motionlab.experiments import benchmark as pb
from motionlab.experiments.runtime import (
    KERNELS,
    NATIVE_BATCH,
    NATIVE_WORKERS,
    WARP_OPTIONS,
    backend_options,
    fast_argument,
    native_argument,
    shared_setup,
    verified_native,
)
from native_eval_check import compare

STEPS = (4, 8, 16)


def issue(
    audit, out, step, path, *, balance, native_group, pack_rows=False, history=None
):
    """Tag the first request of each group. Do not wait for the preceding CSV."""
    options = {
        "reset": step == STEPS[0],
        "balance": balance,
        "native_group": native_group,
        "pack_rows": pack_rows,
    }
    if history and not audit.sent:
        options["history"] = str(history)
    audit.send(step, path, out=out, **options)


def checked_group(audit, index, out):
    start = index * len(STEPS)
    items = audit.sent[start : start + len(STEPS)]
    receipts = audit.receipts[start : start + len(STEPS)]
    if len(items) != len(STEPS) or len(receipts) != len(STEPS):
        raise ValueError("Incomplete audit group")
    rows = []
    baseline = {}
    for step, job, done in zip(STEPS, items, receipts, strict=True):
        name = f"full-{step}"
        csv_file = out / (name + ".csv")
        if (
            job["reset"] != (step == STEPS[0])
            or job["name"] != name
            or done["name"] != name
            or job["output"] != str(csv_file)
            or done["output"] != str(csv_file)
            or done["cases"] != len(audit.expected)
            or done["arrived_s"] < job["published_s"]
        ):
            raise ValueError("Audit reply does not match this group")
        panel = pb.verified_rows(csv_file, name, audit.expected)
        if (
            sum(int(r["success"]) for r in panel) != done["hits"]
            or sum(int(r["attempt_ticks"]) for r in panel) != done["ticks"]
        ):
            raise ValueError("Audit totals disagree")
        for r in panel:
            value = int(r["success"])
            if value not in (0, 1) or int(r["delta"]) != value - baseline.setdefault(
                r["case"], value
            ):
                raise ValueError("Mismatched group baseline")
        rows.extend(panel)
    pb.write_csv(out / "evaluation.csv", rows)
    return {
        "submissions": items,
        "receipts": receipts,
        "native_cases": len(rows),
        "cpu_s": sum(r["seconds"] for r in receipts),
        "last_file_s": receipts[-1]["arrived_s"],
    }


def check_budget(folder, reference):
    rows = [json.loads(s) for s in (folder / "curve.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    if (
        len(rows) != 16
        or summary["episodes"] != 8192
        or any(
            a["update"] != i
            or a["episodes"] != 512
            or a["condition_ids"] != b["condition_ids"]
            for i, (a, b) in enumerate(zip(rows, reference, strict=True), 1)
        )
    ):
        raise ValueError("Changed training budget or condition order")
    return summary


def timing(groups, hot_at):
    """All timestamps refer to a single clock. Count overlapping intervals once."""
    for g in groups:
        g["completed_s"] = max(g["last_file_s"], g["trained_s"])
        g["train_s"] = g["trained_s"] - g["started_s"]
        g["wall_s"] = g["completed_s"] - g["started_s"]
        g["tail_s"] = g["completed_s"] - g["trained_s"]
    ends = [g["completed_s"] for g in groups]
    gaps = [b - a for a, b in itertools.pairwise(ends)]
    if min(gaps, default=0) < 0 or any(g["train_s"] < 0 for g in groups):
        raise ValueError("Invalid group clock")
    return {
        "first_s": ends[0] - hot_at,
        "gaps_s": gaps,
        "mean_interval_s": mean(gaps) if gaps else None,
        "hot_total_s": ends[-1] - hot_at,
        "amortized_s": (ends[-1] - hot_at) / len(groups),
        "mean_cpu_s": mean(g["cpu_s"] for g in groups),
    }


def native_defaults(args, *, single=False):
    """Retain manual ablations and the legacy single-group command's defaults."""
    fields = ("compile_rows", "native_group", "pack_rows", "balance")
    explicit = any(getattr(args, k) is not None for k in fields)
    auto = (
        not single
        and not explicit
        and args.batch_size in (None, NATIVE_BATCH)
        and verified_native()
    )
    fast = auto if args.fast_native is None else args.fast_native
    scalar = args.fast_native is False or (
        not fast and not explicit and args.batch_size in (None, 1)
    )
    if scalar and (
        any(getattr(args, k) for k in fields) or args.batch_size not in (1, None)
    ):
        raise ValueError("Scalar native checking cannot use batched options")
    if args.workers is None:
        args.workers = NATIVE_WORKERS if fast else 18
    if args.batch_size is None:
        args.batch_size = NATIVE_BATCH if fast else 1 if single or scalar else 8
    for key in fields:
        if getattr(args, key) is None:
            setattr(
                args, key, fast or (key == "compile_rows" and not (single or scalar))
            )


def main(args, *, single=False):
    if single and args.groups != 1:
        raise ValueError("Use train.py benchmark for multiple groups")
    native_defaults(args, single=single)
    if args.batch_size == 1 and (args.compile_rows or args.native_group):
        raise ValueError("Compiled or grouped CPU rows require a batch size above one")
    if args.pack_rows and not args.compile_rows:
        raise ValueError("--pack-rows requires --compile-rows")
    if args.groups < 1:
        raise ValueError("At least one group is required")
    if args.profile_stride < 0 or (
        args.profile_stride and (args.concurrent or args.fast_physics)
    ):
        raise ValueError("Sample serial stages without --concurrent or --fast-physics")
    torch.set_num_threads(1)
    task, cfg = pb.workload(args)
    task.fast_physics = False if args.profile_stride else args.fast_physics
    flags = {k: getattr(args, k) for k in KERNELS}
    if any(flags.values()):
        task.acceleration = flags
    options = backend_options(task)
    vars(task).update(options)
    actor, meta = pb.load_policy(task.student)
    cases = pb.training(
        meta["conditions"],
        task.count,
        excluded=pb.geometric_exclusions(task.geometry, task.count),
    )
    ids = pb.labels(cases)
    if ids != cfg["cases"] or len(ids) != 509 or len(cases) != 65:
        raise ValueError("Changed training conditions")
    ref = [
        json.loads(line)
        for line in (args.reference / "curve.jsonl").read_text().splitlines()
    ]
    native = {
        "balance": args.balance,
        "native_group": args.native_group,
        "pack_rows": args.pack_rows,
        "history": args.history,
    }
    args.out.mkdir(parents=True, exist_ok=False)

    def folder_for(number):
        return args.out if single else args.out / f"group-{number:02d}"

    times = list(STEPS) * (args.groups + int(bool(args.qualify)))
    start = perf_counter()
    runs = []
    with pb.service(args, times) as (audit, ready):
        audit.begin()
        qualification = None
        if args.qualify:
            # Reuse exactly the selected historical checkpoints, not live training labels.
            pre = args.out / "qualification"
            pre.mkdir()
            for step in STEPS:
                name = "policy.pt" if step == 16 else f"step{step}.pt"
                issue(audit, pre, step, args.reference / name, **native)
        layout = (cases, task.web, task.cache, task.device, task.threads, task.pairs)
        with pb.worlds(*layout, **options) as shared:
            env, states, context, schedule = shared
            profiler = None
            if getattr(args, "profile_stride", 0):
                from motionlab.infra.profiling import PhysicalProfile

                profiler = PhysicalProfile(args.profile_stride)
                profiler.install(env)
            model = pb.MusclePolicy(actor).to(env.device)
            probe = torch.Generator(device=env.device).manual_seed(task.seed + 97)
            for index in schedule[:2]:
                pb.collect(
                    env, model, meta, states[index], context[index], task.sigma, probe
                )
            del model, actor
            torch.cuda.synchronize(env.device)
            objective = pb.Objective(
                "full", task.student, args.certificates, ids, env.device
            )
            if objective.spec != cfg["objective"]:
                raise ValueError("Unexpected benchmark objective")

            reuse = shared_setup(shared, *layout, **options)
            torch.cuda.synchronize(env.device)
            if args.qualify:
                while len(audit.receipts) < len(STEPS):
                    if audit.errors:
                        raise audit.errors[0]
                    if not audit.reader.is_alive():
                        status = audit.proc.wait(timeout=10)
                        raise RuntimeError(
                            f"Qualification stopped after {len(audit.receipts)} replies, worker exit {status}. See native.log"
                        )
                    if perf_counter() - start > 600:
                        raise TimeoutError("Qualification exceeded 600 s")
                    sleep(0.1)
                qualification = checked_group(audit, 0, pre)
                qualification["comparison"] = compare(
                    args.qualify, [pre / "evaluation.csv"]
                )
                pb.store(pre / "qualification.json", qualification)
                print("qualification", qualification["comparison"], flush=True)
                if not qualification["comparison"]["exact"]:
                    raise ValueError("Native execution changed non-timing fields")
            hot_at = perf_counter() - audit.zero
            cold = perf_counter() - start
            print("prepared", cold, flush=True)
            if profiler is not None:
                profiler.enabled = True
            for number in range(1, args.groups + 1):
                folder = folder_for(number)
                if not single:
                    folder.mkdir()
                task.out = folder / "fit"

                def dispatch(step, path, dest=folder):
                    issue(audit, dest, step, path, **native)

                started = perf_counter() - audit.zero
                # run() reloads the student, optimizer and both RNGs for every repetition.
                pb.run(task, setup=reuse, objective=objective, on_checkpoint=dispatch)
                torch.cuda.synchronize(env.device)
                trained = perf_counter() - audit.zero
                runs.append(
                    {
                        "group": number,
                        "started_s": started,
                        "trained_s": trained,
                        "summary": check_budget(task.out, ref),
                    }
                )
                print("trained", number, trained - started, flush=True)
            if profiler is not None:
                trace = profiler.report()
                for field in ("physical_ticks", "terminal_inclusive_ticks"):
                    if trace[field] != sum(g["summary"][field] for g in runs):
                        raise ValueError("Profile and trainer disagree on " + field)
                pb.store(args.out / "profile.json", trace)
            audit.drain()
        if len(audit.sent) != len(times):
            raise ValueError("Missing group")
        for idx, result in enumerate(runs):
            folder = folder_for(idx + 1)
            result.update(checked_group(audit, idx + int(bool(args.qualify)), folder))
    stats = timing(runs, hot_at)
    report = dict(
        cold_s=cold,
        instrumented=profiler is not None,
        hot_at_s=hot_at,
        native_ready=ready,
        native_settings={
            **native,
            "history": str(args.history) if args.history else None,
            "workers": args.workers,
            "batch_size": args.batch_size,
            "compile_rows": args.compile_rows,
        },
        options={k: options[k] for k in WARP_OPTIONS},
        acceleration=options.get("acceleration", flags),
        reference=pb.sha(args.reference / "config.json"),
        native_source=pb.sha(args.native),
        qualification=qualification,
        groups=runs,
        **stats,
    )
    if single:
        report.update(runs[0])
    else:
        for idx, result in enumerate(runs):
            pb.store(folder_for(idx + 1) / "timing.json", result)
    pb.store(args.out / "timing.json", report)
    print("series", json.dumps(stats), flush=True)
    return report


def parser(p=None, *, single=False):
    if p is None:
        p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--native",
        type=Path,
        default=Path(__file__).resolve().with_name("native_eval.py"),
    )
    if single:
        p.set_defaults(groups=1)
    else:
        p.add_argument("--groups", type=int, default=3)
    p.add_argument("--workers", type=int)
    fast_argument(p)
    native_argument(p)
    for name in KERNELS:
        p.add_argument("--" + name.replace("_", "-"), action="store_true")
    p.add_argument(
        "--profile-stride",
        type=int,
        default=0,
        help="Diagnostic runs only. Sample CUDA stages every N active ticks.",
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument(
        "--history", type=Path, help="Prior single-panel lengths for scheduling only"
    )
    p.add_argument(
        "--qualify",
        type=Path,
        help="Require equality with a frozen reference CSV before timing",
    )
    for name in ("compile-rows", "balance", "native-group", "pack-rows"):
        p.add_argument("--" + name, action=argparse.BooleanOptionalAction)
    for name, value in (
        ("reference", "exp/53-full"),
        ("certificates", "analysis53/baseline256.csv"),
        ("student", "student.pt"),
        ("cache", "reset"),
        ("web", "web"),
        ("geometry", "geometric-only.csv"),
    ):
        p.add_argument("--" + name, type=Path, default=Path(value))
    for name in WARP_OPTIONS:
        p.add_argument("--" + name.replace("_", "-"), action="store_true")
    return p


if __name__ == "__main__":
    main(parser().parse_args())
