"""Mixed-physique training and from-standing native tests for muscle PPO."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import torch

from family_cohort import digest, evaluation, labels, original, partitions, training
from family_ppo import load_starts
from family_study import evaluate_set, load_policy, store
from motor_ppo import (
    LayerwiseAdam,
    MusclePolicy,
    collect,
    fit_origin,
    optimize,
    trainable,
)
from muscle_batch import NativeWorld
from subjects import build


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(record, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            torch.save(record, f)
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def prepare(args):
    """Build cached free-standing resets in disjoint worker partitions."""
    if not 0 <= args.index < args.workers:
        raise ValueError("Invalid partition")
    torch.set_num_threads(1)
    started = time.monotonic()
    for i, (s, ww) in enumerate(training(labels(original()), args.count)):
        if i % args.workers == args.index:
            m = build(s)
            load_starts(m, args.web, ww, s, "cpu", torch.float64, args.cache)
            print(i, s, len(ww), round(time.monotonic() - started, 3), flush=True)


def teach(args):
    """Parallel, restartable Web-to-Teacher jobs, restricted to training cases."""
    from family_study import generate

    if min(args.workers, args.threads) < 1 or not 0 <= args.index < args.workers:
        raise ValueError("Invalid worker")
    torch.set_num_threads(1)
    train = training(labels(original()), args.count)
    skip = len(training(labels(original()), args.after))
    if skip >= len(train) or args.width not in (270, 350):
        raise ValueError("Select a nonempty group with a common stance")
    for i, (s, widths) in enumerate(train[skip:]):
        if i % args.workers != args.index:
            continue
        if args.width not in widths:
            raise ValueError("Not in the preregistered training conditions")
        generate(
            args.web,
            args.root,
            [args.width],
            s.values(),
            threads=args.threads,
            return_state=True,
            task="depth",
        )


def layout(plan, pairs):
    """Return fixed model IDs for Warp and a cyclic set of within-body widths.

    Rotate stances within each physique when there are fewer pairs than
    distinct starts. A full-size batch repeats only complete subject sets.
    """
    sizes = np.array([len(ww) for _, ww in plan], dtype=int)
    if pairs < len(plan) or min(sizes) < 1:
        raise ValueError("Need at least one pair per physical subject")
    if pairs >= sizes.sum():
        if pairs % sizes.sum():
            raise ValueError("Use whole repeats of a balanced cohort")
        row = np.arange(sizes.sum())
        return np.repeat(np.arange(len(plan)), sizes).tolist() * (pairs // len(row)), [
            np.tile(row, pairs // len(row))
        ]
    ideal = pairs * sizes / sizes.sum()
    counts = np.maximum(1, np.floor(ideal).astype(int))
    while counts.sum() < pairs:
        counts[np.argmax(ideal - counts)] += 1
    while counts.sum() > pairs:
        counts[np.argmax(np.where(counts > 1, counts - ideal, -np.inf))] -= 1
    ids = np.repeat(np.arange(len(plan)), counts).tolist()
    rows = []
    for j in range(
        math.lcm(
            *(int(n // math.gcd(n, k)) for n, k in zip(sizes, counts, strict=True))
        )
    ):
        rows.append(
            np.concatenate(
                [
                    (np.arange(k) + j * k) % n + start
                    for n, k, start in zip(
                        sizes, counts, sizes.cumsum() - sizes, strict=True
                    )
                ]
            )
        )
    return ids, rows


def tiled_layout(plan, pairs, tile_pairs):
    """Combine consecutive physical cohorts without losing partial stance sets."""
    if tile_pairs is None:
        return layout(plan, pairs)
    if tile_pairs <= 0 or pairs < tile_pairs or pairs % tile_pairs:
        raise ValueError("Parallel pairs must be whole repeats of the base tile")
    ids, rows = layout(plan, tile_pairs)
    n = pairs // tile_pairs
    return ids * n, [
        np.concatenate([rows[(i + j) % len(rows)] for j in range(n)])
        for i in range(0, math.lcm(n, len(rows)), n)
    ]


@contextmanager
def worlds(
    plan,
    web,
    cache,
    device,
    threads,
    pairs,
    *,
    trace_limits=False,
    compact=False,
    tile_pairs=None,
    slots=None,
    dynamics_only=False,
    fused_mass=False,
    parallel_paths=False,
):
    if (compact or slots is not None) and trace_limits:
        raise ValueError("Do not retire a potentially recoverable joint excursion")
    if (fused_mass or parallel_paths) and not dynamics_only:
        raise ValueError("Choose the audited dynamics-only schedule for these kernels")
    if (
        fused_mass
        and torch.device(device if device != "native" else "cpu").type != "cuda"
    ):
        raise ValueError("The fused mass kernel requires a CUDA device")
    if device == "native" and (
        slots is not None or dynamics_only or fused_mass or parallel_paths
    ):
        raise ValueError("Slot queues and the dynamics-only path need Warp")
    if slots is not None and (
        compact
        or not tile_pairs
        or slots <= 0
        or slots % tile_pairs
        or 2 * pairs % slots
        or slots >= 2 * pairs
    ):
        raise ValueError(
            "Use fewer physical slots, whole matching tiles and a full final wave"
        )
    scope = nullcontext()
    if device != "native":
        from warp_batch import WarpWorld, warp_scope

        scope = warp_scope(device)
    with scope:
        models = []
        starts = []
        conditions = []
        for s, ww in plan:
            m = build(s)
            models.append(m)
            x, c = load_starts(m, web, ww, s, "cpu", torch.float64, cache)
            starts.append(x)
            conditions.append(c)
        ids, order = tiled_layout(plan, pairs, tile_pairs)
        subjects = models, (ids * 2)[:slots]
        if device == "native":
            env = NativeWorld(
                models[0],
                2 * pairs,
                threads,
                subjects=subjects,
                trace_limits=trace_limits,
            )
        else:
            env = WarpWorld(
                models[0],
                slots or 2 * pairs,
                device,
                subjects=subjects,
                trace_limits=trace_limits,
                dynamics_only=dynamics_only,
                fused_mass=fused_mass,
                parallel_paths=parallel_paths,
            )
        try:
            if slots is not None:
                from rollout_pool import PhysicsPool

                env = PhysicsPool(env)
            if compact:
                from compact_rollout import CompactWorld

                env = CompactWorld(env)
            x = torch.cat(starts).to(device=env.device, dtype=env.dtype)
            c = torch.cat(conditions).to(env.device)
            indices = torch.as_tensor(np.stack(order), device=env.device).repeat(1, 2)
            yield env, x, c, indices
        finally:
            env.close()


def describe(batch, indices):
    o = batch.outcome
    ok = o["hit"]
    count = len(ok) // 2
    return {
        "episodes": len(ok),
        "hits": int(ok.sum()),
        "useful_decisions": int(batch.active.sum()),
        "valid_ticks": int(o["valid"].sum()),
        "strict_ticks": int(o.get("strict_valid", o["valid"]).sum()),
        "restored_episodes": int(
            (o["valid"] > o.get("strict_valid", o["valid"])).sum()
        ),
        "paired_changes": int((ok[:count] != ok[count:]).sum()),
        "return": float(o["score"].mean()),
        "mean_depth": float(o["depth"].mean()),
        "reached": int((o["depth"] >= 400.0).sum()),
        "condition_ids": indices[:count].tolist(),
        "pair_hits": (ok[:count].int() + ok[count:].int()).tolist(),
    }


def normalize(net, plan, web, cache):
    """Fit on the 16 original training starts even when scaling to 1024."""
    if plan[:3] != original():
        raise ValueError("Original three training subjects required")
    inputs = [
        load_starts(build(s), web, ww, s, "cpu", torch.float64, cache)
        for s, ww in original()
    ]
    x, c = (torch.cat(items) for items in zip(*inputs, strict=True))
    return fit_origin(net, x, c)


def expand(
    student, web, output, examples, cache=None, *, previous=None, data_root=Path(".")
):
    """Add verified demonstrations to the existing Student, then validate separately."""
    from conditioned_motor import admitted, extend_conditions
    from deep_feedback import simulate
    from family_study import key, subject
    from student_data import accumulated_folders, check_states, ledger, require_history
    from subjects import Shape

    if output.exists():
        raise FileExistsError(output)
    start_time = time.monotonic()
    torch.set_num_threads(1)
    net, meta = load_policy(student)
    if set(meta["conditions"]) != set(labels(original())) or meta.get("rl_conditions"):
        raise ValueError("Start from the original supervised student")
    if meta["architecture"] != "conditional-muscle-v1":
        raise ValueError("Expected the supervised student")
    history = ledger()
    examples = accumulated_folders(meta, data_root, examples, history)
    net.eval()
    reference = None
    protected = []
    models = {}
    for s, widths in original():
        m = models[s] = build(s)
        x, c = load_starts(m, web, widths, s, "cpu", torch.float64, cache)
        protected.append(c)
        if s == original()[0][0]:
            j = widths.index(310)
            trial = simulate(
                m, x[j].numpy(), net.controller(c[j]), meta["block"], meta["period"]
            )
            _, states, _ = admitted(m, trial, meta["goal"], meta["block"])
            hidden = None
            rows = []
            with torch.no_grad():
                code = net.encode(c[j])
                for state in torch.from_numpy(states):
                    _, hidden = net(state, code, hidden)
                    rows.append(hidden)
            reference = torch.stack(rows)
    if reference is None:
        raise ValueError("Missing original reference")
    extra, sources = [], []
    conditions = list(meta["conditions"])
    allowed = set(labels(training(conditions, 1024)))
    for folder in examples:
        m, x, info = subject(folder, models)
        tag = key(info["width"], Shape(*info["shape"]))
        admission = json.loads((folder / "admission.json").read_text())
        if not (
            tag == info["key"] == admission["case"]
            and tag in allowed
            and tag not in conditions
            and admission["admitted"]
        ):
            raise ValueError(f"Invalid, held-out or duplicate source {tag}")
        # Use only successful independent serial replays, on the same CPU build.
        with np.load(folder / "serial.npz", allow_pickle=False) as f:
            run_data = dict(f)
        if not np.array_equal(run_data["states"][0], x):
            raise ValueError("Changed starting state")
        with np.load(folder / "search.npz", allow_pickle=False) as f:
            if not np.array_equal(run_data["u"], f["u"]):
                raise ValueError("Teacher commands differ from admission")
        check_states(history, tag, run_data["states"])
        extra.append(admitted(m, run_data, meta["goal"], meta["block"]))
        conditions.append(tag)
        sources.append(
            {
                "key": tag,
                "steps": admission["training_steps"],
                "source": hashlib.sha256(run_data["u"].tobytes()).hexdigest(),
            }
        )
    require_history(
        {
            **meta,
            "conditions": conditions,
            "condition_count": len(conditions),
            "labels": [*meta["labels"], *sources],
        },
        previous=previous,
    )
    fit_time = time.monotonic()
    err = extend_conditions(net.double(), torch.cat(protected), reference, extra)
    meta = {
        **meta,
        "conditions": conditions,
        "condition_count": len(conditions),
        "labels": [*meta["labels"], *sources],
        "parent_student": sha(student),
        "new_fit_max": err,
        "preparation_s": fit_time - start_time,
        "fit_s": time.monotonic() - fit_time,
        "rank": net.encoder.shape[1],
        "cohort": digest(),
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    save(dict(**meta, state=net.float().state_dict()), output)
    store(output.with_suffix(".json"), meta)
    print(
        "trained", len(conditions), "including", len(extra), "additional demonstrations"
    )


def baseline(student, web, output, cache=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    motor, meta = load_policy(student)
    training(meta["conditions"], 1024)
    plan = original()
    orig = normalize(motor, plan, web, cache)
    actor = MusclePolicy(motor, sensor_origin=orig)
    meta = {
        **meta,
        "source": sha(student),
        "cohort": digest(),
        "update": 0,
        "rl_conditions": [],
        "algorithm": "muscle-ppo-v1",
    }
    save(actor.record(meta), output)


def geometric_exclusions(path, count):
    """Read only offline geometry, never success or rollout-dependent fields."""
    order = labels(training(labels(original()), count))
    with Path(path).open() as f:
        rows = [(r["case"], r["ik_path"]) for r in csv.DictReader(f)]
    data = dict(rows)
    if len(rows) != len(data) or any(data.get(k) not in {"0", "1"} for k in order):
        raise ValueError(
            "Geometry results must cover the requested training split once"
        )
    return [k for k in order if data[k] == "0"]


def run(args, *, setup=None, objective=None, on_checkpoint=None):
    if min(args.updates, args.threads, args.pairs, args.epochs, args.save_every) < 1:
        raise ValueError("Expected positive counts")
    if args.seed < 0 or not 0 < args.sigma < 1 or not 0 <= args.error < 1:
        raise ValueError("Specify positive exploration and nonnegative execution error")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    net, meta = load_policy(args.student)
    if args.resume and args.warm:
        raise ValueError("Choose either a complete resume or a warm start")
    if any(i < 1 or i > args.updates for i in args.keep):
        raise ValueError("Invalid intermediate checkpoint")
    if args.geometry:
        args.excluded = geometric_exclusions(args.geometry, args.count)
        args.geometry_sha256 = sha(args.geometry)
    cases = training(meta["conditions"], args.count, excluded=args.excluded)
    ids = labels(cases)
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    config.update(
        student=sha(args.student),
        warm=sha(args.warm) if args.warm else None,
        cohort=digest(),
        cases=ids,
        period=meta["period"],
        block=meta["block"],
        goal=meta["goal"],
        mujoco=meta["mujoco"],
        torch=str(torch.__version__),
    )
    if objective is not None:
        config["objective"] = objective.spec
    if config["period"] != 461 or config["block"] != 4 or config["goal"] != 400:
        raise ValueError("Unexpected training task")
    origin = normalize(net, cases, args.web, args.cache) if args.recenter else None
    if args.warm:
        old, prior = load_policy(args.warm)
        if (
            not isinstance(old, MusclePolicy)
            or old.relative != args.relative
            or (old.sensor_origin is not None) != args.recenter
            or prior.get("source") != config["student"]
            or prior.get("cohort") != config["cohort"]
            or not set(prior["rl_conditions"]).issubset(ids)
        ):
            raise ValueError("Warm start is incompatible with the student or cohort")
        net.load_state_dict(old.motor.state_dict())
        origin = old.sensor_origin
        config["prior_updates"] = prior.get("prior_updates", 0) + prior["update"]
    args.out.mkdir(exist_ok=False, parents=True)
    store(args.out / "config.json", config)
    first = time.perf_counter()
    with (setup or worlds)(
        cases,
        args.web,
        args.cache,
        args.device,
        args.threads,
        args.pairs,
        trace_limits=args.recover_limits,
        compact=args.compact,
        tile_pairs=args.tile_pairs,
        slots=args.slots,
        dynamics_only=args.dynamics_only,
        fused_mass=getattr(args, "fused_mass", False),
        parallel_paths=getattr(args, "parallel_paths", False),
    ) as (
        env,
        x,
        c,
        schedule,
    ):
        actor = (
            MusclePolicy(net, args.relative, sensor_origin=origin)
            .to(env.device)
            .train()
        )
        if args.context_only:
            for name, param in trainable(actor).items():
                if name not in ("motor.encoder", "motor.response_context"):
                    param.requires_grad_(False)
        config["trainable"] = {k: v.numel() for k, v in trainable(actor).items()}
        optimizer_type = LayerwiseAdam if args.layerwise else torch.optim.Adam
        opt = optimizer_type(trainable(actor).values(), lr=args.lr)
        rng = torch.Generator(device=env.device).manual_seed(97 + args.seed)
        error_rng = torch.Generator(device=env.device).manual_seed(157 + args.seed)
        start = 0
        if args.resume:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
            if ckpt["settings"].get("geometry_sha256") != args.geometry_sha256:
                raise ValueError("Changed geometry report")
            if ckpt["settings"].get("tile_pairs") != args.tile_pairs:
                raise ValueError("Changed physical batch schedule")
            if ckpt["settings"].get("slots") != args.slots:
                raise ValueError("Changed physical slot count")
            for key in ("fused_mass", "parallel_paths"):
                if ckpt["settings"].get(key, False) != config.get(key, False):
                    raise ValueError("Changed backend when resuming")
            for key in (
                "seed",
                "pairs",
                "count",
                "relative",
                "recenter",
                "context_only",
                "layerwise",
                "compact",
                "dynamics_only",
                "recover_limits",
                "error",
                "sigma",
                "max_kl",
                "epochs",
                "cohort",
                "device",
                "student",
                "cases",
                "mujoco",
                "block",
                "period",
            ):
                if ckpt["settings"].get(key, False) != config[key]:
                    raise ValueError(f"Changed resume configuration {key}")
            for key in ("warm", "prior_updates"):
                config[key] = ckpt["settings"].get(key)
            if ckpt["settings"].get("objective") != config.get("objective"):
                raise ValueError("Resume must use the original learning objective")
            actor.motor.load_state_dict(ckpt["state"])
            if args.recenter:
                actor.sensor_origin.copy_(ckpt["sensor_origin"])
            opt.load_state_dict(ckpt["optimizer"])
            rng.set_state(ckpt["rng"])
            error_rng.set_state(ckpt["error_rng"])
            start = ckpt["update"]
            if args.updates <= start:
                raise ValueError("Resume needs a larger final update")
        if args.device != "native":
            config["fields"] = env.changed_fields
            if env.device.type == "cuda":
                config["gpu"] = torch.cuda.get_device_name(env.device)
        config["start_update"] = start
        config["setup_s"] = time.perf_counter() - first
        store(args.out / "config.json", config)
        print(
            "ready",
            len(cases),
            len(ids),
            env.lanes,
            env.device,
            round(config["setup_s"], 2),
            flush=True,
        )
        rows = []
        with (args.out / "curve.jsonl").open("w") as out:
            for i in range(start, args.updates):
                idx = schedule[i % len(schedule)]
                t0 = time.perf_counter()
                batch = collect(
                    env,
                    actor,
                    meta,
                    x[idx],
                    c[idx],
                    args.sigma,
                    rng,
                    execution_error=args.error,
                    error_rng=error_rng,
                    keep_metrics=objective is not None,
                    recover_limits=args.recover_limits,
                )
                extra = objective(batch, idx) if objective is not None else {}
                stats = describe(batch, idx)
                stats.update(extra)
                stats["physical_ticks"] = (
                    env.physical_ticks
                    if args.compact or args.slots
                    else len(idx) * meta["period"]
                )
                stats["terminal_inclusive_ticks"] = stats["valid_ticks"] + int(
                    (batch.outcome["valid"] < meta["period"]).sum()
                )
                if (
                    args.compact or args.slots
                ) and env.terminal_inclusive_ticks != stats["terminal_inclusive_ticks"]:
                    raise RuntimeError("Compaction changed the terminal boundaries")
                if args.slots:
                    stats["refills"] = env.refills
                t1 = time.perf_counter()
                result = optimize(
                    actor, opt, batch, epochs=args.epochs, max_kl=args.max_kl
                )
                t2 = time.perf_counter()
                row = dict(
                    update=i + 1,
                    rollout_s=t1 - t0,
                    update_s=t2 - t1,
                    seconds=t2 - first,
                    **stats,
                    **result,
                )
                if env.device.type == "cuda":
                    row["memory_gb"] = (
                        torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
                    ) / 1e9
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(
                    i + 1,
                    stats["hits"],
                    stats["valid_ticks"],
                    result["epochs_accepted"],
                    f"{result['kl']:.5g}",
                    f"{result['command_rms']:.5g}",
                    round(t1 - t0, 2),
                    round(t2 - t1, 2),
                    round(t2 - first, 1),
                    flush=True,
                )
                rows.append(row)
                del batch
                milestone = i + 1 in args.keep
                if milestone or (i + 1) % args.save_every == 0 or i + 1 == args.updates:
                    updated = {
                        **meta,
                        "rl_conditions": ids,
                        "cohort": digest(),
                        "update": i + 1,
                        "prior_updates": config.get("prior_updates") or 0,
                        "source": config["student"],
                        "algorithm": "muscle-ppo-v1",
                    }
                    record = actor.record(updated)
                    if milestone:
                        save(record, args.out / f"step{i + 1}.pt")
                        if on_checkpoint is not None:
                            on_checkpoint(i + 1, args.out / f"step{i + 1}.pt")
                    if args.optimizer:
                        record.update(
                            settings=config,
                            optimizer=opt.state_dict(),
                            update=i + 1,
                            rng=rng.get_state(),
                            error_rng=error_rng.get_state(),
                        )
                    save(record, args.out / "policy.pt")
                    if (
                        on_checkpoint is not None
                        and i + 1 == args.updates
                        and not milestone
                    ):
                        on_checkpoint(i + 1, args.out / "policy.pt")
        summary = {
            k: sum(r[k] for r in rows)
            for k in (
                "hits",
                "episodes",
                "useful_decisions",
                "valid_ticks",
                "strict_ticks",
                "restored_episodes",
                "physical_ticks",
                "terminal_inclusive_ticks",
                "rollout_s",
                "update_s",
                "epochs_accepted",
            )
        }
        summary.update(
            wall_s=time.perf_counter() - first,
            updates=len(rows),
            start=start,
            policy=sha(args.out / "policy.pt"),
            steps=summary["physical_ticks"],
            scheduled_ticks=meta["period"] * summary["episodes"],
        )
        store(args.out / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def extension(student, web, checkpoint, out, cache, more):
    """Resume with the recorded optimizer and identical task, sampling and device."""
    if more < 1:
        raise ValueError("Specify a positive number of additional rounds")
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = record["settings"]
    if record["architecture"] != "muscle-ppo-v1" or not all(
        key in record for key in ("rng", "error_rng", "optimizer", "update")
    ):
        raise ValueError("Need a complete muscle PPO --optimizer checkpoint")
    args = {
        key: settings[key]
        for key in (
            "count",
            "pairs",
            "epochs",
            "threads",
            "seed",
            "lr",
            "sigma",
            "max_kl",
            "error",
            "device",
            "relative",
            "context_only",
            "save_every",
        )
    }
    return argparse.Namespace(
        **args,
        task="train",
        student=student,
        web=web,
        cache=cache,
        out=out,
        warm=None,
        resume=checkpoint,
        optimizer=True,
        keep=[],
        updates=record["update"] + more,
        geometry=None,
        geometry_sha256=settings.get("geometry_sha256"),
        excluded=settings.get("excluded", []),
        layerwise=settings.get("layerwise", False),
        compact=settings.get("compact", False),
        tile_pairs=settings.get("tile_pairs"),
        slots=settings.get("slots"),
        dynamics_only=settings.get("dynamics_only", False),
        fused_mass=settings.get("fused_mass", False),
        parallel_paths=settings.get("parallel_paths", False),
        recenter=settings.get("recenter", False),
        recover_limits=settings.get("recover_limits", False),
    )


def validation_cases(split, seen):
    if split == "train_broad":
        # Report all 256 even when the geometry screen excluded some from PPO.
        return partitions()["broad"]
    if split in ("train64", "train256"):
        return training(labels(original()), int(split[5:]))
    return evaluation(split, seen)


def validation_partition(cases, index, workers):
    """Balanced contiguous ranges reuse the same compiled body across widths."""
    n = sum(len(ww) for _, ww in cases)
    if not 0 <= index < workers <= n:
        raise ValueError("Invalid validation worker")
    a, b = index * n // workers, (index + 1) * n // workers
    result = []
    for s, widths in cases:
        subset = widths[max(0, a) : max(0, b)]
        if subset:
            result.append((s, subset))
        a -= len(widths)
        b -= len(widths)
    return result


def validate(weights, web, output, split, workers=1):
    """Disjoint native simulations. Merge only complete per-condition panels."""
    from deep_audit import write_csv

    if not weights:
        raise ValueError("At least one evaluation policy required")
    if output.exists():
        raise FileExistsError(output)
    order = labels(validation_cases(split, set()))
    if workers < 1 or workers > len(order):
        raise ValueError("Use at most one worker per case")
    if workers == 1:
        return _validate(weights, web, output, split, 0, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        tasks = [
            pool.submit(
                _validate, weights, web, Path(tmp) / f"{i}.csv", split, i, workers
            )
            for i in range(workers)
        ]
        found = [row for task in tasks for row in task.result()]
    rows = {(r["case"], r["policy"]): r for r in found}
    if len(rows) != len(found) or len(rows) != len(order) * len(weights):
        raise ValueError("Missing or duplicate evaluation")
    merged = [rows[k, name] for k in order for name, _ in weights]
    write_csv(output, merged)
    return merged


def _validate(weights, web, output, split, index, workers):
    base = None
    torch.set_num_threads(1)
    models = []
    seen = set()
    for name, path in weights:
        policy, meta = load_policy(path)
        if meta.get("cohort", digest()) != digest():
            raise ValueError("Different split in checkpoint")
        if models and any(
            meta[k] != base[k] for k in ("period", "block", "goal", "mujoco")
        ):
            raise ValueError("Incompatible tasks")
        if not models:
            base = meta
        training(meta["conditions"], 1024)
        seen.update(meta["conditions"])
        seen.update(meta.get("rl_conditions", []))
        models.append((name, policy.eval().requires_grad_(False)))
    if len({name for name, _ in models}) != len(models):
        raise ValueError("Use distinct model labels")
    cases = validation_partition(validation_cases(split, seen), index, workers)
    if output.exists():
        raise FileExistsError(output)
    return evaluate_set(
        models,
        {**base, "rl_conditions": sorted(seen)},
        web,
        output,
        cases,
        [],
        0.0,
        held=split not in ("anchor", "train64", "train256", "train_broad"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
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
    train.add_argument("--count", type=int, default=256)
    train.add_argument("--geometry", type=Path, help="Pre-training reachability CSV")
    train.set_defaults(excluded=[], geometry_sha256=None)
    train.add_argument("--pairs", type=int, default=1024)
    train.add_argument(
        "--tile-pairs",
        type=int,
        help="Group consecutive base batches with fixed body assignments",
    )
    train.add_argument("--updates", type=int, default=64)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--threads", type=int, default=6)
    train.add_argument("--lr", type=float, default=1.0e-8)
    train.add_argument(
        "--layerwise", action="store_true", help="Use LAMB with --lr as relative step"
    )
    train.add_argument("--sigma", type=float, default=0.0006)
    train.add_argument("--max-kl", type=float, default=0.025)
    train.add_argument("--error", type=float, default=0.0)
    train.add_argument("--device", default="native")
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
    train.add_argument("--save-every", type=int, default=8)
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
    opts = parser.parse_args()
    if opts.task == "teach":
        teach(opts)
    elif opts.task == "expand":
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
        run(opts)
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
