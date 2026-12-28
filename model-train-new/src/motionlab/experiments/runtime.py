"""Compose the requested physical backend and resets without owning any optimizer."""

import csv
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from family_cohort import digest, labels, original, training
from motionlab.artifacts import save, sha
from motionlab.infra.compact import CompactWorld, PhysicsPool
from motionlab.infra.layout import tiled_layout
from motionlab.infra.native import NativeWorld
from motionlab.models import MusclePolicy, fit_origin
from motionlab.policies import load_policy
from motionlab.resets import load_starts
from motionlab.tasks import squat
from subjects import build


WARP_OPTIONS = ("compact", "dynamics_only", "fused_mass", "parallel_paths")
KERNELS = ("graph_pack", "fused_tree", "fused_loads", "specialize_factor", "concurrent")


def backend_options(args):
    """Resolve the opt-in CUDA schedule before world creation and recording."""
    fast = getattr(args, "fast_physics", False)
    options = {k: fast or getattr(args, k, False) for k in WARP_OPTIONS}
    kernels = (
        dict.fromkeys(KERNELS, True) if fast else getattr(args, "acceleration", None)
    )
    if kernels:
        if (
            args.device == "native"
            or torch.device(args.device).type != "cuda"
            or getattr(args, "recover_limits", False)
            or getattr(args, "slots", None) is not None
            or not options["compact"]
            or not options["dynamics_only"]
        ):
            raise ValueError(
                "Accelerated physics requires compact CUDA, strict terminals and no slot queue"
            )
        if not kernels.keys() <= set(KERNELS) or not all(
            type(v) is bool for v in kernels.values()
        ):
            raise ValueError("Unknown physical dispatch options")
        options["acceleration"] = kernels
    return options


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
    acceleration=None,
    task=squat,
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
        from motionlab.infra.warp import WarpWorld, warp_scope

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
                env = PhysicsPool(env)
            if compact:
                env = CompactWorld(env, terminal=task.strict_terminal)
            if acceleration:
                from motionlab.infra.acceleration import Acceleration

                Acceleration(**acceleration).install(env)
            x = torch.cat(starts).to(device=env.device, dtype=env.dtype)
            c = torch.cat(conditions).to(env.device)
            indices = torch.as_tensor(np.stack(order), device=env.device).repeat(1, 2)
            yield env, x, c, indices
        finally:
            env.close()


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
