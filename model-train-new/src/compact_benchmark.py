"""Paired performance audit of terminal compaction on the production actor.

Each timed batch starts from the same weights and uses a scratch PPO update.
No checkpoint is written. First use, device profiling and parity hashes are
outside steady-state timing. Different lane counts consume the same streams
in complete cohorts. Run each size in a fresh process.
"""

import argparse
import itertools
import json
import time
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from compact_rollout import CompactWorld
from family_cohort import labels, training
from family_scale import describe, geometric_exclusions, normalize, sha, worlds
from family_study import load_policy, store
from motor_ppo import LayerwiseAdam, MusclePolicy, collect, optimize, trainable
from rollout_speed import Timer


def latency(args, actor, meta, subject):
    """Measure one isolated person from standing. No PPO, no warmup in latency."""
    from family_ppo import load_starts
    from muscle_batch import backend
    from subjects import build

    if args.lanes != 1 or args.trace or args.slots or args.dynamics_only:
        raise ValueError("Use one normal world for latency")
    scope = nullcontext()
    if args.device != "native":
        from warp_batch import warp_scope

        scope = warp_scope(args.device)
    m = build(subject)
    with scope:
        world = backend(m, 1, 1, args.device)
        try:
            x, c = load_starts(
                m, args.web, [330], subject, "cpu", torch.float64, args.cache
            )
            x = x.to(device=world.device, dtype=world.dtype)
            c = c.to(world.device)
            actor = actor.to(world.device).train()
            timings = []
            for index in range(4):
                if world.device.type == "cuda":
                    torch.cuda.synchronize(world.device)
                t = time.perf_counter()
                timer = Timer(world.device)
                batch = collect(
                    world, actor, meta, x, c, 0, None, paired=False, profile=timer
                )
                stages = timer.finish()
                row = {
                    "elapsed_s": time.perf_counter() - t,
                    "stages": stages,
                    "valid": int(batch.outcome["valid"][0]),
                    "hit": bool(batch.outcome["hit"][0]),
                    "depth_mm": float(batch.outcome["depth"][0]),
                    "warmup": index == 0,
                }
                timings.append(row)
                print("single", row, flush=True)
            store(
                args.out / "latency.json",
                {
                    "width_mm": 330,
                    "student": sha(args.student),
                    "device": str(world.device),
                    "gpu": torch.cuda.get_device_name(world.device)
                    if world.device.type == "cuda"
                    else None,
                    "dt": m.opt.timestep,
                    "period": meta["period"],
                    "block": meta["block"],
                    "samples": timings,
                },
            )
        finally:
            world.close()


def trace_stages(world, initial, actor, meta, condition, streams, sigma):
    """Separate, instrumented CUDA graph. Sample all phases without double counting.

    Warp events placed at the boundaries of calls in the pinned 3.16 Euler
    graph are re-recorded on replay. Only the diagnostic run synchronizes to
    read the events. Throughput is measured on the original unmodified graph.
    """
    import mujoco_warp as mw
    import warp as wp
    from mujoco_warp._src import forward as f

    if world.engine != "warp" or mw.__version__ != "3.16.0":
        raise ValueError("Stage instrumentation expects MuJoCo Warp 3.16.0")
    cuda = world.device.type == "cuda"
    events = []
    samples = []

    def mark(key):
        if not cuda:
            events.append((key, time.perf_counter()))
        elif torch.cuda.is_current_stream_capturing():
            event = wp.Event(enable_timing=True)
            wp.record_event(event, external=True)
            events.append((key, event))

    def monitor(stack, obj, method, key, after=None):
        original = getattr(obj, method)

        def call(*a, **kw):
            mark(key)
            result = original(*a, **kw)
            if after:
                mark(after)
            return result

        stack.enter_context(patch.object(obj, method, call))

    world.graph = None

    def install(stack):
        if world.dynamics_only:
            import warp_dynamics

            kernel = world.integrate.keywords
            factor = kernel.get("factor")
            trans = kernel.get("transmission")
            paths = kernel.get("paths")
            monitor(stack, mw, "kinematics", "kinematics")
            if paths is None:
                monitor(stack, warp_dynamics, "path_geometry", "tendon")
            else:
                monitor(stack, paths, "evaluate", "tendon")
            monitor(stack, mw, "crb", "inertia")
            monitor(stack, mw, "collision", "collision")
            monitor(stack, mw, "make_constraint", "constraints")
            monitor(
                stack,
                trans or mw,
                "update" if trans else "transmission",
                "transmission_sensors",
            )
            monitor(
                stack, trans or mw, "velocity" if trans else "fwd_velocity", "velocity"
            )
            monitor(stack, mw, "fwd_actuation", "muscles")
            monitor(
                stack,
                factor or mw,
                "acceleration" if factor else "fwd_acceleration",
                "acceleration",
            )
            monitor(stack, mw, "solve", "solver")
            monitor(stack, mw, "sensor_acc", "acc_sensors")
            monitor(stack, factor or mw, "euler", "integration")
            monitor(stack, world, "_contact", "contact_loads_limits")
            monitor(stack, world, "_step", "begin", "end")
            return
        # Substeps use forward.fwd_kinematics; only post-step readout calls
        # the public alias directly. Don't instrument that internal work twice.
        monitor(stack, f, "fwd_kinematics", "kinematics")
        monitor(stack, f.smooth, "tendon", "tendon")
        monitor(stack, f.smooth, "crb", "inertia")
        monitor(stack, f.collision_driver, "collision", "collision")
        monitor(stack, f.constraint, "make_constraint", "constraints")
        monitor(stack, f.smooth, "transmission", "transmission_sensors")
        monitor(stack, f, "fwd_velocity", "velocity")
        monitor(stack, f, "fwd_actuation", "muscles")
        monitor(stack, f, "fwd_acceleration", "acceleration")
        monitor(stack, f.solver, "solve", "solver")
        monitor(stack, f.sensor, "sensor_acc", "acc_sensors")
        monitor(stack, f, "euler", "integration")
        monitor(stack, world, "_contact", "contact_loads_limits")
        monitor(stack, mw, "fwd_kinematics", "post_kinematics", "readout")
        monitor(stack, world, "_step", "begin", "end")

    original_step = world.step
    iterations = wp.to_torch(world.data.solver_niter)
    rows = wp.to_torch(world.data.nefc)
    solver_stats = []
    tick = 0

    def timed(u):
        nonlocal tick
        if not cuda:
            events.clear()
        result = original_step(u)
        if tick % 10 == 0:
            if sum(key == "solver" for key, _ in events) != 5:
                raise RuntimeError("Unexpected graph execution order")
            if cuda:
                wp.synchronize_stream()
            times = defaultdict(float)
            for (key, a), (_, b) in itertools.pairwise(events):
                times[key] += (
                    wp.get_event_elapsed_time(a, b, synchronize=False)
                    if cuda
                    else (b - a) * 1000.0
                )
            samples.append({"tick": tick, "ms": dict(times)})
            solver_stats.append(
                (iterations.cpu().flatten().clone(), rows.cpu().flatten().clone())
            )
        tick += 1
        return result

    if not cuda:
        world.start(initial)
        original_step(initial[:, -world.m.na :])
    with ExitStack() as stack:
        install(stack)
        stack.enter_context(patch.object(world, "step", timed))
        result = collect(
            world, actor, meta, initial, condition, sigma, None, noise_tile=streams
        )
    world.graph = None
    length = result.outcome["valid"].cpu()
    for item, (niter, nefc) in zip(samples, solver_stats, strict=True):
        live = length >= item["tick"]
        item["needed"] = int(live.sum())
        for mask, name in ((live, "needed"), (~live, "past_failure")):
            if mask.any():
                for values, key in ((niter, "iterations"), (nefc, "constraints")):
                    item[name + "_" + key + "_mean"] = float(
                        values[mask].float().mean()
                    )
                    item[name + "_" + key + "_max"] = int(values[mask].max())
    return {"samples": samples, "hits": int(result.outcome["hit"].sum())}


def digest_live(batch):
    h = sha256()
    for t in range(0, len(batch.active), 8):
        mask = batch.active[t : t + 8]
        for value in (batch.state, batch.mean, batch.noise):
            h.update(value[t : t + 8][mask].cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def measure(world, actor, meta, x, c, idx, streams, args, *, warm):
    device = world.device
    params = trainable(actor).values()
    optimizer = (
        LayerwiseAdam(params, lr=1e-6)
        if args.layerwise
        else torch.optim.Adam(params, lr=1e-8)
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    timer = Timer(device)
    timer.mark("inputs")
    batch = collect(
        world,
        actor,
        meta,
        x[idx],
        c[idx],
        args.sigma,
        None,
        noise_tile=streams,
        profile=timer,
    )
    timer.mark("stats")
    row = describe(batch, idx)
    del row["condition_ids"], row["pair_hits"]
    row["valid_full"] = int((batch.outcome["valid"] == meta["period"]).sum())
    row["returned"] = int(batch.outcome["returned"].sum())
    terminal = row["valid_ticks"] + row["episodes"] - row["valid_full"]
    if getattr(world, "terminal_inclusive_ticks", terminal) != terminal:
        raise RuntimeError("Unexpected number of terminal ticks")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    timer.mark("ppo")
    result = optimize(actor, optimizer, batch, epochs=2)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t2 = time.perf_counter()
    stages = timer.finish()
    row.update(
        stages=stages,
        collect_s=t1 - t0,
        update_s=t2 - t1,
        seconds=t2 - t0,
        physical_ticks=getattr(world, "physical_ticks", len(idx) * meta["period"]),
        needed_ticks=terminal,
        warmup=warm,
        kl=result["kl"],
        loss=result["loss"],
        accepted=result["epochs_accepted"],
    )
    if device.type == "cuda":
        row["gpu_used_gb"] = (
            torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        ) / 1e9
    if not warm:
        row["live_sha256"] = digest_live(batch)
        width = len(idx) // (2 * len(streams))
        row["stream_sha256"] = [
            sha256(part.contiguous().cpu().numpy().tobytes()).hexdigest()
            for part in batch.noise[:, : len(idx) // 2].split(width, dim=1)
        ]
    return row, {
        k: batch.outcome[k].cpu()
        for k in ("hit", "valid", "score", "depth", "returned")
    }


def run(args):
    torch.set_num_threads(1)
    tile = args.tile_pairs if args.tile_pairs is not None else args.count
    if not args.single and (
        min(args.lanes, args.budget, tile) <= 0
        or args.lanes % (tile * 2)
        or args.budget % args.lanes
    ):
        raise ValueError(
            "Each sample must cover whole paired cohorts and fit the budget"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    net, meta = load_policy(args.student)
    excluded = geometric_exclusions(args.geometry, args.count) if args.geometry else []
    plan = training(meta["conditions"], args.count, excluded=excluded)
    if (meta["period"], meta["block"], meta["goal"]) != (461, 4, 400):
        raise ValueError("Not the 400 mm single-squat experiment")
    if not isinstance(net, MusclePolicy):
        origin = normalize(net, plan, args.web, args.cache) if args.recenter else None
        net = MusclePolicy(net, sensor_origin=origin)
    if args.single:
        return latency(args, net, meta, plan[0][0])
    start = time.perf_counter()
    with worlds(
        plan,
        args.web,
        args.cache,
        args.device,
        args.threads,
        args.lanes // 2,
        tile_pairs=tile,
        slots=args.slots,
        dynamics_only=args.dynamics_only,
        fused_mass=args.fused_mass,
        parallel_paths=args.parallel_paths,
    ) as (env, x, c, schedule):
        actor = net.to(env.device).train()
        initial = deepcopy(actor.state_dict())
        idx = schedule[0]
        tiles = args.lanes // (2 * tile)

        def streams(i):
            return [
                torch.Generator(device=env.device).manual_seed(
                    args.seed + tiles * i + j
                )
                for j in range(tiles)
            ]

        info = {
            "lanes": args.lanes,
            "slots": args.slots,
            "dynamics_only": args.dynamics_only,
            "fused_mass": args.fused_mass,
            "parallel_paths": args.parallel_paths,
            "budget": args.budget,
            "seed": args.seed,
            "sigma": args.sigma,
            "conditions": labels(plan),
            "tile_pairs": tile,
            "layerwise": args.layerwise,
            "excluded": excluded,
            "geometry": sha(args.geometry) if args.geometry else None,
            "bodies": len(plan),
            "trainable": sum(p.numel() for p in trainable(actor).values()),
            "student": sha(args.student),
            "device": str(env.device),
            "recenter": actor.sensor_origin is not None,
            "torch": str(torch.__version__),
            "mujoco": meta["mujoco"],
            "dt": env.m.opt.timestep,
            "tolerance": env.m.opt.tolerance,
            "iterations": env.m.opt.iterations,
            "linesearch": env.m.opt.ls_iterations,
            "setup_s": time.perf_counter() - start,
        }
        if env.device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name(env.device)
        store(args.out / "config.json", info)
        print("ready", args.lanes, info["setup_s"], flush=True)
        if args.trace:
            trace = trace_stages(
                env, x[idx], actor, meta, c[idx], streams(0), args.sigma
            )
            store(args.out / "trace.json", trace)
            print("stages", len(trace["samples"]), trace["hits"], flush=True)
            return
        baseline = {}
        kinds = ("fixed",) if args.fixed_only else ("fixed", "compact")
        for kind in ("pool",) if args.slots else kinds:
            if kind == "compact" and env.engine == "warp":
                # Release old fixed graph before expanding repeated model fields.
                env.graph = None
                if hasattr(env, "output"):
                    del env.output
                if env.device.type == "cuda":
                    torch.cuda.empty_cache()
            world = CompactWorld(env) if kind == "compact" else env
            try:
                for i in range(-1, args.budget // args.lanes):
                    idx = schedule[max(i, 0) % len(schedule)]
                    actor.load_state_dict(initial)
                    row, details = measure(
                        world,
                        actor,
                        meta,
                        x,
                        c,
                        idx,
                        streams(i if i >= 0 else args.budget // args.lanes),
                        args,
                        warm=i < 0,
                    )
                    row.update(kind=kind, iteration=i)
                    row["tile_ids"] = idx[: args.lanes // 2].tolist()
                    if kind == "pool":
                        row["refills"] = env.refills
                        row["outcomes"] = {k: v.tolist() for k, v in details.items()}
                    elif kind == "fixed":
                        row["outcomes"] = {k: v.tolist() for k, v in details.items()}
                        baseline[i] = row, details
                    else:
                        row["outcomes"] = {k: v.tolist() for k, v in details.items()}
                        ref, other = baseline[i]
                        for k in ("hit", "valid", "returned"):
                            row["changed_" + k] = int((other[k] != details[k]).sum())
                        for k in ("depth", "score"):
                            row["max_delta_" + k] = float(
                                (other[k] - details[k]).abs().max()
                            )
                        if i >= 0:
                            row["identical_live"] = (
                                ref["live_sha256"] == row["live_sha256"]
                            )
                        row["delta_kl"] = abs(row["kl"] - ref["kl"])
                        row["delta_loss"] = abs(row["loss"] - ref["loss"])
                        row["changed_acceptance"] = row["accepted"] != ref["accepted"]
                    with (args.out / "batches.jsonl").open("a") as f:
                        print(json.dumps(row, allow_nan=False), file=f)
                    print(
                        kind,
                        i,
                        round(row["seconds"], 3),
                        row["hits"],
                        row["physical_ticks"],
                        row.get("changed_valid"),
                        row.get("identical_live"),
                        flush=True,
                    )
            finally:
                if kind == "compact":
                    world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student", type=Path)
    p.add_argument("web", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--lanes", type=int, required=True)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--tile-pairs", type=int)
    p.add_argument("--slots", type=int)
    p.add_argument("--dynamics-only", action="store_true")
    p.add_argument("--fused-mass", action="store_true")
    p.add_argument("--parallel-paths", action="store_true")
    p.add_argument("--geometry", type=Path)
    p.add_argument("--layerwise", action="store_true")
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cache", type=Path)
    p.add_argument("--sigma", type=float, default=0.0006)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--fixed-only", action="store_true")
    p.add_argument("--single", action="store_true")
    p.add_argument("--recenter", action="store_true")
    run(p.parse_args())
