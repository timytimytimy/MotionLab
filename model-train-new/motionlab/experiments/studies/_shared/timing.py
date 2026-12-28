"""Timing utilities shared by archived studies."""

import itertools
import time
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch

import torch

from motionlab.experiments.benchmark import collect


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
            from motionlab.infra import warp_dynamics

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
