"""Offline Web to verified excitations, with optional measured response branches."""

import json

import numpy as np
import torch

from motionlab.evaluation.replay import replay
from motionlab.data.feedback import collect
from motionlab.data.reference import make_reference
from motionlab.data.search import train
from motionlab.data.cohort import labels, original, training
from motionlab.body.anatomy import key
from motionlab.data.artifacts import store
from motionlab.data.examples import admitted, attach, subject
from motionlab.body.subjects import Shape, build, standing


def audit(m, x, folder):
    result = replay(m, x, folder, save=True)
    accepted = bool(result["pass"] and result["hips_below_knees"])
    result["admitted"] = int(accepted)
    store(folder / "admission.json", result)
    print(
        folder.name,
        "admitted",
        accepted,
        "depth",
        round(result["physical_prefix_peak_mm"], 3),
        result["first_failure"],
        flush=True,
    )
    return accepted


def generate(
    web,
    root,
    widths,
    shape,
    threads=4,
    return_state=False,
    measure=False,
    task="none",
    inward=False,
    movement_ticks=400,
):
    # Keep the full 461-record physical task, including the unchanged final hold test.
    if not isinstance(movement_ticks, int) or not 261 <= movement_ticks <= 411:
        raise ValueError("A 461-tick reference must include 50 to 200 standing ticks")
    s = Shape(*shape)
    m = build(s)
    root.mkdir(parents=True, exist_ok=True)
    for width in widths:
        name = key(width, s)
        folder = root / name
        init = root / (name + "-start.npz")
        ref = root / (name + "-ref.npz")
        if folder.exists():
            m, x, info = subject(folder, {s: m})
            cfg = json.loads((folder / "config.json").read_text())
            if (
                info["key"] != name
                or cfg.get("return_state", False) != return_state
                or cfg.get("task", "none") != task
                or cfg["duration"] != movement_ticks
                or cfg["hold"] != 461 - movement_ticks
            ):
                raise ValueError("Previous job had another condition or objective")
        else:
            start = standing(m, web, width)
            np.savez_compressed(init, **start)
            reference = make_reference(
                m, start["stand"], web, smooth=True, width=width / 1000
            )
            np.savez_compressed(ref, **reference)
            train(
                init,
                ref,
                folder,
                movement_ticks,
                461 - movement_ticks,
                4,
                3,
                2,
                threads,
                0,
                inverse=True,
                shear=True,
                refresh=True,
                spatial=True,
                bounded=True,
                precision=True,
                balance=True,
                band_scale=True,
                geometry=True,
                upper=True,
                subject=m,
                return_state=return_state,
                task=task,
            )
            x = attach(m, folder, start, s, width)
        if audit(m, x, folder) and measure:
            probe(m, x, folder, threads, inward=inward)


def probe(m, x, folder, threads, *, inward=False):
    out = folder / "interior"
    if (out / "config.json").exists():
        cfg = json.loads((out / "config.json").read_text())
        if cfg.get("shifted_ticks") and not inward:
            raise ValueError("This measurement required shifted pairs")
        return
    if out.exists() and not any(out.iterdir()):
        out.rmdir()
    with np.load(folder / "serial.npz", allow_pickle=False) as data:
        run = dict(data)
    admitted(m, run, 400, 4)
    collect(
        m, x, run, 4, 5, 0.001, threads, out, goal=400, interior=True, inward=inward
    )


def visits(
    student,
    examples,
    threads=4,
    lanes=64,
    seed=1239,
    low=0.0001,
    high=0.002,
    inward=False,
):
    """Collect feedback training transitions on each example's own anatomy."""
    from motionlab.data.corrections import collect_visits

    cache = {}
    for folder in examples:
        m, x, info = subject(folder, cache)
        if not json.loads((folder / "admission.json").read_text())["admitted"]:
            raise ValueError(f"Invalid physical source {info['key']}")
        probe(m, x, folder, threads, inward=inward)
        collect_visits(
            m,
            x,
            folder / "interior",
            student,
            folder / "visits",
            lanes=lanes,
            seed=seed,
            threads=threads,
            low=low,
            high=high,
            family=True,
        )


def teach(args):
    """Parallel, restartable Web-to-Teacher jobs, restricted to training cases."""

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
