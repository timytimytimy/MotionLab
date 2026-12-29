"""Qualification of full muscle tapes on training bodies only, including toe turnout."""

from collections import Counter
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter as now

import numpy as np
import torch

from motionlab.body.subjects import Shape
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.candidates import CandidateBatch
from motionlab.infra.decisions import native_trials
from motionlab.training.trajectory_batch import search_windows
from motionlab.tasks.squat_progress import BLOCK, PERIOD
from .calibration import check_body
from .closure import assessment
from .harvest import setup, SOURCES
from .lesson import Batched
from motionlab.body.foot_axis import toe_axis
from .population import Population

ANGLES = (20.0, 21.0, 22.0, 23.0, 24.0, 24.5, 25.0, 25.5, 26.0, 27.0, 28.0, 29.0, 30.0)


def validate(angles, n, group="rollin"):
    from .cohort import correction_roster

    roster = correction_roster()
    if (
        not angles
        or len(set(angles)) != len(angles)
        or not set(angles) <= set(ANGLES)
        or group not in roster
        or not 1 <= n <= len(roster[group]) // 3
    ):
        raise ValueError("Unknown training conditions or held-out angle")


def reference(folder, asset, pop):
    preset = json.loads((folder / "summary.json").read_text())
    spec = preset["cfg"]
    path = folder / "responses.npz"
    if (
        preset["sha"] != sha(path)
        or spec["measurements"] != sha(asset)
        or spec["goal"] != 480.0
        or spec["pitch"] != 25.0
        or Shape(*spec["shape"]) != Shape()
    ):
        raise ValueError("Foreign response measurements")
    check_body(pop.default, preset["body"], asset)
    with np.load(path, allow_pickle=False) as f:
        ref = dict(f)
    if (
        ref["ticks"].sum() != PERIOD
        or not (ref["ticks"][:-1] == BLOCK).all()
        or ref["J"].shape[1] < 4
    ):
        raise ValueError("Wrong decision interval")
    return preset, ref


def stage(a, pop, style, run):
    t = now()
    preset, ref = reference(a.inputs / SOURCES[style], a.archive, pop)
    width = preset["cfg"]["width"]
    m, x, tags, c = setup(pop, 450, width, a.angles, a.subjects, a.group)
    angle = np.repeat(a.angles, len(tags))
    labels = tags * len(a.angles)
    axis = np.asarray([toe_axis(b, s) for b, s in zip(m, x, strict=True)])
    if np.max(np.abs(axis - angle[:, None])) > 0.1:
        raise ValueError("Reset does not reflect requested foot orientation")
    world = Batched(m, x, ref, a.threads, 4, 480.0)
    batch = None
    try:
        if a.device != "cpu":
            task = world.task
            batch = CandidateBatch(
                m, x, task.out.qi, task.out.vi, 1, a.device, concurrent=True
            )
        start = now()
        print("optimize", width, len(m), round(start - t, 3), flush=True)
        u, stats = search_windows(world, batch=batch, iterations=a.iterations)
        elapsed = now() - start
    finally:
        if batch is not None:
            batch.close()
        world.close()
    tape = iter(u)
    trials, details = native_trials(
        m, x, lambda unused: next(tape), block=BLOCK, period=PERIOD, workers=a.threads
    )
    table = assessment(m, trials, labels, 480.0)
    for row, ang, (right, left) in zip(table, angle, axis, strict=True):
        row.update(angle=ang, axis_r=right, axis_l=left, source=width)
    pick = np.flatnonzero([r["atg_contact"] for r in table])
    report = dict(
        style=style,
        width=width,
        anchor=preset["teacher"],
        ref=preset["sha"],
        cases=len(m),
        accepted=len(pick),
        admitted=[labels[i] for i in pick],
        prepare_s=start - t,
        optimize_s=elapsed,
        work=stats,
        verify=details,
        angles={str(p): int((angle[pick] == p).sum()) for p in a.angles},
        failures=dict(
            Counter(r["first_failure"] for r in table if not r["atg_contact"])
        ),
    )
    run.csv(f"cases-{style}.csv", table)
    if len(pick):
        states = np.stack([trials[i]["states"][:-1:BLOCK] for i in pick])
        commands = np.stack([trials[i]["u"][::BLOCK] for i in pick])
        if not np.array_equal(states[:, 0], x[pick]) or not np.array_equal(
            commands, u[:, pick].transpose(1, 0, 2)
        ):
            raise RuntimeError("Native tape was not applied verbatim")
        filename = f"demonstrations-{style}.npz"
        run.arrays(
            filename,
            states=states,
            commands=commands,
            angle=angle[pick],
            axis=axis[pick],
            indices=pick,
            features=c[pick],
        )
        report["samples"] = sha(a.out / filename)
    report["total_s"] = now() - t
    print(json.dumps(report, ensure_ascii=False), flush=True)
    run.json(f"result-{style}.json", report)
    return report


@torch.no_grad()
def main(a):
    validate(a.angles, a.subjects, a.group)
    torch.set_num_threads(1)
    context = nullcontext()
    if a.device != "cpu":
        from motionlab.infra.warp import warp_scope

        context = warp_scope(a.device)
    with workdir(a.out, peak=512 * MIB) as run, context:
        begin = now()
        pop = Population(a.archive, a.web, a.cache)
        run.json(
            "parameters.json",
            dict(
                angles=a.angles,
                subjects=a.subjects,
                group=a.group,
                threads=a.threads,
                engine=a.device,
                iterations=a.iterations,
                measurements=sha(a.archive),
                styles=a.styles,
            ),
        )
        records = [stage(a, pop, i, run) for i in a.styles]
        run.json("summary.json", dict(reports=records, total_s=now() - begin))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("web", "archive", "inputs", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--styles", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2]
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--group", choices=("rollin", "extended"), default="rollin")
    p.add_argument("--subjects", type=int, default=24)
    p.add_argument("--angles", nargs="+", type=float, default=[25.0])
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--iterations", type=int, default=3)
    main(p.parse_args())
