"""Compose the requested physical backend and resets without owning any optimizer."""

import argparse
import csv
import platform
import shutil
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import mujoco
import numpy as np
import torch

from motionlab.data.cohort import digest, labels, original, training
from motionlab.data.artifacts import save, sha
from motionlab.experiments.checkpoints import read_resume
from motionlab.experiments.settings import NATIVE
from motionlab.infra.compact import CompactWorld, PhysicsPool
from motionlab.infra.layout import assigned_layout, tiled_layout
from motionlab.infra.native import NativeWorld
from motionlab.models import MusclePolicy, fit_origin
from motionlab.models.policies import load_policy
from motionlab.body.resets import load_starts
from motionlab.tasks import squat
from motionlab.body.subjects import build

WARP_OPTIONS = ("compact", "dynamics_only", "fused_mass", "parallel_paths")
KERNELS = ("graph_pack", "fused_tree", "fused_loads", "specialize_factor", "concurrent")
NATIVE_WORKERS = NATIVE["workers"]
NATIVE_BATCH = NATIVE["batch_size"]


def verified_linux():
    """Host ABI used by the independent 1,584-row native comparison."""
    return (
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and str(torch.__version__) == "2.8.0+cu128"
        and mujoco.__version__ == "3.16.0"
    )


def verified_cuda(device):
    """Restrict automatic CUDA selection to the tested Warp stack and card."""
    if not (verified_linux() and shutil.which("nvcc") and torch.cuda.is_available()):
        return False
    if (
        torch.cuda.get_device_name(device)
        != "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    ):
        return False
    import mujoco_warp
    import warp

    return mujoco_warp.__version__ == "3.16.0" and warp.__version__ == "1.18.0"


def verified_native():
    return verified_linux() and shutil.which("cc") is not None


def ppo_weights(weights):
    """Inspect format without materializing model or optimizer storage."""
    for _, path in weights:
        try:
            meta = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        except (OSError, RuntimeError):
            return False  # Old non-zip archives still have the ordinary loader.
        if meta.get("architecture") != "muscle-ppo-v1":
            return False
    return bool(weights)


def fast_argument(parser):
    parser.add_argument(
        "--fast-physics",
        action=argparse.BooleanOptionalAction,
        help="Override automatic CUDA selection for a new run. Resumes preserve the saved backend.",
    )


def native_argument(parser):
    parser.add_argument(
        "--fast-native",
        action=argparse.BooleanOptionalAction,
        help="Override automatic PPO batching. Disable for independent scalar verification.",
    )


def backend_options(args, *, task=squat):
    """Resolve once before building the worlds. Explicit partial schedules win over auto."""
    selected = getattr(args, "fast_physics", False)
    options = {k: getattr(args, k, False) for k in WARP_OPTIONS}
    kernels = getattr(args, "acceleration", None)
    manual = any(options.values()) or kernels is not None
    resume = getattr(args, "resume", None)
    if resume and hasattr(args, "fast_physics"):
        # CLI train/phase may lack the original switches. extend and a reused
        # phase already carry the expanded plan and are checked again by restore.
        saved = read_resume(resume, metadata_only=True)["settings"]
        if saved["device"] != args.device:
            raise ValueError("Changed resume device")
        original = {k: saved.get(k, False) for k in WARP_OPTIONS}
        recorded = saved.get("acceleration")
        if selected is False and recorded:
            raise ValueError("Cannot disable the recorded physical dispatch on resume")
        if selected or manual:
            requested = dict.fromkeys(KERNELS, True) if selected else kernels
            if (
                requested != recorded
                or (dict.fromkeys(WARP_OPTIONS, True) if selected else options)
                != original
            ):
                raise ValueError("Changed physical dispatch when resuming")
        options, kernels = original, recorded
    elif selected or (
        selected is None
        and not resume
        and not manual
        and task is squat
        and args.device != "native"
        and torch.device(args.device).type == "cuda"
        and getattr(args, "pairs", None) == 256
        and not getattr(args, "recover_limits", False)
        and getattr(args, "slots", None) is None
        and getattr(args, "tile_pairs", None) is None
        and verified_cuda(args.device)
    ):
        options = dict.fromkeys(WARP_OPTIONS, True)
        kernels = dict.fromkeys(KERNELS, True)
    if kernels is not None and (
        not isinstance(kernels, dict)
        or not kernels.keys() <= set(KERNELS)
        or not all(type(v) is bool for v in kernels.values())
    ):
        raise ValueError("Unknown physical dispatch options")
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
        if kernels.get("concurrent") and not options["parallel_paths"]:
            raise ValueError("Concurrent constraints require parallel paths")
        if kernels.get("specialize_factor") and not options["fused_mass"]:
            raise ValueError("Factor specialization requires fused mass")
        options["acceleration"] = dict(kernels)
    return options


def shared_setup(shared, cases, web, cache, device, threads, pairs, **backend):
    """Lend prebuilt worlds only to runners with exactly the same layout."""
    expected = (cases, web, cache, device, threads, pairs)
    options = dict(backend, trace_limits=False, tile_pairs=None, slots=None)

    def reuse(plan, data, resets, target, workers, size, **requested):
        if (
            plan,
            data,
            resets,
            target,
            workers,
            size,
        ) != expected or requested != options:
            raise ValueError("Shared physical layout changed")
        return nullcontext(shared)

    return reuse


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
    pair_indices=None,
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
        if pair_indices is None:
            ids, order = tiled_layout(plan, pairs, tile_pairs)
        else:
            if tile_pairs is not None or slots is not None:
                raise ValueError("Cannot override the tiled slot schedule")
            ids, order = assigned_layout(plan, pairs, pair_indices)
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
