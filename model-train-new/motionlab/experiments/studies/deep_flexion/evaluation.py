"""Strict body-specific closure. All movements start standing and use one saved policy."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.evaluation.metrics import simulate, result
from motionlab.models import MotorNet
from motionlab.models.policies import load_policy
from motionlab.tasks.squat_progress import PERIOD, BLOCK

from .anatomy import source, assemble
from .calibration import check_body
from .batch import pool
from .cohort import groups, CHECK, BLIND
from .motion import anatomy_metrics


def panel(name, meta):
    centre = meta["condition"]["width"]
    if name == "train":
        tags = meta.get("conditions", [key(centre, Shape())])
        cases = {}
        for case in tags:
            w, *s = map(float, case.split("-"))
            cases.setdefault(Shape(*s), []).append(int(w))
        return list(cases.items())
    result = groups(name, meta["condition"].get("cohort_width", centre))
    from motionlab.data.cohort import labels

    reserved = set(labels(result))
    if name in CHECK + BLIND and reserved.intersection(meta.get("conditions", [])):
        raise ValueError("An evaluation condition entered training")
    return result


def load(weights, archive):
    device = torch.load(weights, map_location="cpu", weights_only=True)
    from .context import ARCH, StandingContext
    from .technique import ARCH as MODEL, Technique

    family = device["architecture"] in ("conditional-muscle-v1", ARCH, MODEL)
    if device["architecture"] == MODEL:
        net, meta = Technique.restore(device)
    elif device["architecture"] == ARCH:
        net, meta = StandingContext.restore(device)
    else:
        net, meta = load_policy(weights) if family else MotorNet.load(weights)
    m = assemble(source(archive))
    if (
        meta["inputs"]["measurements"] != sha(archive)
        or meta["period"] != PERIOD
        or meta["block"] != BLOCK
    ):
        raise ValueError("Different high-flexion body or decision schedule")
    check_body(m, meta["inputs"]["physics"], archive)
    return net.eval(), meta, family


def assess(web, archive, cache, checkpoint, out, splits, *, save=False):
    torch.set_num_threads(1)
    t = time.perf_counter()
    policy, meta, family = load(checkpoint, archive)
    settings = meta["condition"]
    known = set(meta.get("conditions", [key(settings["width"], Shape())]))
    stats = dict(policy=sha(checkpoint), splits=splits, results={})
    rows = []
    for split in splits:
        cases = panel(split, meta)
        start = time.perf_counter()
        panel_rows = []
        for shape, widths in cases:
            m, xs, names, measure = pool(
                web, archive, cache, [(shape, widths)], settings["pitch"]
            )
            for body, x, tag, c in zip(m, xs, names, measure, strict=True):
                from .technique import measurements as inspect_reset

                obs = inspect_reset(policy, [m], x[None], c[None])[0]
                ctrl = policy.controller(obs) if family else policy
                tic = time.perf_counter()
                r = simulate(body, x, ctrl, BLOCK, PERIOD)
                elapsed = time.perf_counter() - tic
                grade = anatomy_metrics(body, r, result(body, r, meta["goal"]))
                if grade["success"] and not grade["atg_contact"]:
                    grade["first_failure"] = "未达双侧腿部接触"
                if save and grade["atg_contact"]:
                    np.savez_compressed(out / (tag + ".npz"), **r)
                row = dict(
                    split=split,
                    case=tag,
                    trained=int(tag in known),
                    width=c[0] * 1000,
                    femur=shape.femur,
                    tibia=shape.tibia,
                    lumbar=shape.lumbar,
                    seconds=elapsed,
                    **grade,
                )
                rows.append(row)
                panel_rows.append(row)
                print(
                    split,
                    tag,
                    grade["atg_contact"],
                    grade["uninterrupted_ticks"],
                    round(grade["physical_prefix_peak_mm"], 2),
                    grade["first_failure"],
                    grade.get("nearest_joint", ""),
                    flush=True,
                )
            fields = dict.fromkeys(k for r in rows for k in r)
            write_csv(out / "evaluation.csv", [fields | r for r in rows])
        stats["results"][split] = dict(
            cases=len(panel_rows),
            reached=sum(x["reached"] for x in panel_rows),
            returned=sum(x["success"] for x in panel_rows),
            deep=sum(x["atg_contact"] for x in panel_rows),
            seconds=time.perf_counter() - start,
        )
    stats.update(
        wall_s=time.perf_counter() - t, steps=5 * sum(r["attempt_ticks"] for r in rows)
    )
    store(out / "summary.json", stats)
    print(stats, flush=True)
    return stats


def main():
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/65/resets"))
    p.add_argument("--splits", nargs="+", default=["dev", "far"])
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    assess(a.web, a.archive, a.cache, a.checkpoint, a.out, a.splits, save=a.save)


if __name__ == "__main__":
    main()
