"""One policy across many refills, with a decision budget and native certification."""

import json
from time import perf_counter

import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.decision_trace import describe, summarize
from motionlab.evaluation.tracking_standing import standing
from motionlab.experiments.workspace import workdir
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.policy_execution import HeadExecution
from motionlab.tasks.tracking_rules import TrackingRules
from motionlab.training.decision_batch import advance


def emit(**detail):
    print(json.dumps(detail, allow_nan=False), flush=True)


def evaluate(run, lib, record, rules, step):
    start = perf_counter()
    from motionlab.experiments.tracking import restore_policy

    policy = restore_policy(record).eval()
    rows = []
    for model, ref in zip(lib.models, lib.clips, strict=True):
        rows.extend(standing(policy, model, ref, rules, step))
    selected = [r for r in rows if "training_ticks" in r]
    outcome = dict(
        step=step,
        cases=len(selected),
        training_ms=sum(r["training_ticks"] for r in selected) * 10 / len(selected),
        training_finish=sum(r["training_finished_reference"] for r in selected),
        strict40=sum(r["strict40"] for r in selected),
        strict_zero40=sum(r["strict40"] for r in rows if r["activation"] == "zero"),
        strict_zero80=sum(
            r["valid_ticks"] >= 8 for r in rows if r["activation"] == "zero"
        ),
        strict_recruited80=sum(
            r["valid_ticks"] >= 8 for r in rows if r["activation"] == "recruit"
        ),
        strict_recruited40=sum(
            r["strict40"] for r in rows if r["activation"] == "recruit"
        ),
        returned=sum(r["reached_and_returned"] for r in selected),
        historic_atg=sum(r["historic_atg"] for r in selected),
        native_s=perf_counter() - start,
    )
    run.json(f"eval-{step:06}.json", dict(summary=outcome, rows=rows))
    emit(event="native", **outcome)
    if step and (outcome["strict_zero40"] or outcome["strict_recruited40"]):
        # Protect the most recent independently surviving checkpoint.
        run.index["best"] = run.index["saved"][-1]["name"]
        run.json("rolling.json", run.index, replace=True)


def write_history(run, history):
    data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in history).encode()
    run.disk.publish("curve.jsonl", len(data), lambda f: f.write(data), replace=True)


def train(opts, args, config, started):
    from motionlab.experiments.tracking import (
        BOUND,
        Library,
        Session,
        dense,
        verify_snapshot,
    )

    rules = TrackingRules(
        args.reset_activation == "zero",
        args.training_stop == "markers",
        args.training_score == "kinesis",
        prefix_stop=args.training_stop == "prefix",
        progress=args.training_score in ("progress", "continuous"),
        continuous=args.training_score == "continuous",
        onset=getattr(args, "onset_severity", False),
    )
    if args.policy_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested Metal is unavailable")
    bound = 4 * BOUND if dense(args) else BOUND
    with workdir(opts.out, resume=opts.resume, peak=bound) as run:
        if not opts.resume:
            run.json("config.json", config)
        lib = Library(opts.library, opts.donor, args)
        if not opts.resume:
            run.csv("qualification.csv", lib.log)
        prepared = perf_counter() - started
        emit(
            event="qualified",
            passed=len(lib.starts),
            proposed=len(lib.log),
            preparation_s=prepared,
        )
        world = NativeWorld(
            lib.unique[0],
            args.lanes,
            args.threads,
            subjects=(lib.unique, lib.ids),
            trace_limits=rules.progress,
        )
        try:
            saved = (
                torch.load(run.latest(), map_location="cpu", weights_only=True)
                if opts.resume
                else None
            )
            if saved is not None and (
                saved["config"] != config or saved["step"] > opts.updates
            ):
                raise ValueError("Incompatible snapshot or total")
            live = Session(lib, args, world.device, saved)
            reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
            weight = torch.as_tensor(lib.weight, dtype=world.dtype)
            executor = HeadExecution(
                live.policy,
                args.policy_device,
                args.microbatch,
                metal_attention=getattr(args, "metal_attention", False),
            )
            params = sum(p.numel() for p in live.policy.parameters())
            emit(
                event="ready",
                params=params,
                setup_s=perf_counter() - started,
                step=live.step,
            )
            if not opts.resume:
                evaluate(run, lib, live.policy.record(), rules, 0)
            while live.step < opts.updates:
                step = live.step + 1
                details = []
                first = [] if dense(args) else None
                mark = 0

                def record(episode, starts, details=details, step=step):
                    details.extend(describe(episode, starts, lib.clips, step))

                def progress(n, elapsed, step=step):
                    nonlocal mark
                    if n * 4 // args.decisions_per_batch > mark:
                        mark = n * 4 // args.decisions_per_batch
                        emit(event="collect", step=step, decisions=n, seconds=elapsed)

                result = advance(
                    live,
                    lib,
                    reader,
                    weight,
                    rules,
                    executor,
                    record,
                    progress,
                    first_advantages=first,
                )
                if first is not None:
                    for row, advantage in zip(details, first, strict=True):
                        row["first_gae"] = advantage
                result.update(step=step, **summarize(details))
                if result["decisions"] != sum(r["decisions"] for r in details):
                    raise RuntimeError("Incomplete attempt ledger")
                result.update(physical_substeps=result["credited_substeps"])
                live.step = step
                live.history.append(result)
                run.csv(f"attempts-{step:06}.csv", details)
                run.snapshot(
                    step,
                    live.record(config),
                    bound=bound,
                    validate=lambda obj: verify_snapshot(
                        obj, config, live, lib, world.device
                    ),
                )
                write_history(run, live.history)
                emit(event="update", **result)
                if step % 5 == 0 or step == opts.updates:
                    snapshot = torch.load(
                        run.latest(), map_location="cpu", weights_only=True
                    )
                    evaluate(run, lib, snapshot["policy"], rules, step)
        finally:
            world.close()
        if not (run.root / f"eval-{live.step:06}.json").exists():
            snapshot = torch.load(run.latest(), map_location="cpu", weights_only=True)
            evaluate(run, lib, snapshot["policy"], rules, live.step)
        write_history(run, live.history)
        panels = [
            json.loads(p.read_text()) for p in sorted(run.root.glob("eval-*.json"))
        ]
        run.csv(
            "evaluation.csv",
            [row for item in panels for row in item["rows"]],
            replace=opts.resume,
        )
        report = dict(
            mode="decision-ppo",
            updates=live.step,
            params=params,
            policy=run.index["saved"][-1]["sha256"],
            verified=True,
            qualified=len(lib.starts),
            proposed=len(lib.log),
            decisions=sum(x["decisions"] for x in live.history),
            physical_substeps=sum(x["physical_substeps"] for x in live.history),
            rollout_s=sum(x["rollout_s"] for x in live.history),
            update_s=sum(x["update_s"] for x in live.history),
            evaluations=[p["summary"] for p in panels],
            preparation_s=prepared,
            rotated_bytes=run.index["removed"],
            resumed=opts.resume,
            wall_s=perf_counter() - started,
        )
        run.json("summary.json", report, replace=True)
        emit(event="complete", **report)
    return 0
