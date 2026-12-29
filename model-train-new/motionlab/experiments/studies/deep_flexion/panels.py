"""Evaluate multiple policies on one immutable batch of standing states."""

from pathlib import Path
import argparse
from collections import Counter
import hashlib
import time
import numpy as np
import torch

from motionlab.body.foot_axis import toe_axis
from motionlab.data.artifacts import sha
from motionlab.infra.decisions import native_trials
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from motionlab.experiments.workspace import workdir
from .closure import assessment
from .cohort import BLIND, CHECK, correction_roster
from .evaluation import load, panel
from .population import Population
from .technique import measurements


def collect(pop, cfg, splits, angles):
    models = []
    states = []
    conditions = []
    roster = []
    seen = set()
    for angle in angles:
        for name in splits:
            m, x, tags, c = pop.setup(panel(name, cfg), pitch=angle)
            for b, start, tag in zip(m, x, tags, strict=True):
                if (tag, angle) in seen:
                    raise ValueError("Repeated condition")
                seen.add((tag, angle))
                right, left = toe_axis(b, start)
                roster.append(
                    dict(
                        split=name,
                        case=tag,
                        angle=angle,
                        axis_r=right,
                        axis_l=left,
                        reset=hashlib.sha256(start).hexdigest(),
                    )
                )
            models.extend(m)
            states.extend(x)
            conditions.extend(c)
    return models, np.array(states), roster, np.array(conditions)


def summarize(rows):
    summary = []
    for name, angle in dict.fromkeys((r["split"], r["angle"]) for r in rows):
        group = [r for r in rows if r["split"] == name and r["angle"] == angle]
        passed = [r for r in group if r["atg_contact"]]

        def avg(k):
            return float(np.mean([r[k] for r in passed])) if passed else None

        summary.append(
            dict(
                policy=group[0]["policy"],
                split=name,
                angle=angle,
                n=len(group),
                hits=len(passed),
                deep=sum(r["reached"] for r in group),
                held=sum(r["uninterrupted_ticks"] == r["period_ticks"] for r in group),
                ticks=float(np.mean([r["uninterrupted_ticks"] for r in group])),
                depth_mm=avg("physical_prefix_peak_mm"),
                lumbar_deg=avg("lumbar_change_deg"),
                foot_axis_deg=float(
                    np.mean([(r["axis_l"] + r["axis_r"]) / 2 for r in group])
                ),
                reasons=dict(
                    Counter(r["first_failure"] for r in group if not r["atg_contact"])
                ),
            )
        )
    return summary


def bench(
    actor,
    cfg,
    batch,
    *,
    workers=20,
    device="cuda:0",
    name="policy",
    chunk=96,
    shards=1,
    observe=None,
):
    t = time.perf_counter()
    models, starts, roster, c = batch
    actor = actor.to(device).eval()
    c = measurements(actor, models, starts, c)
    rows = []
    stats = []
    for j in range(0, len(starts), chunk):
        q = slice(j, j + chunk)
        act = Conditional(actor, c[q], project=StaticProduct)
        if observe is not None:
            act = observe(act, starts[q])
        trials, rec = native_trials(
            models[q],
            starts[q],
            act,
            block=cfg["block"],
            period=cfg["period"],
            workers=workers,
            shards=shards,
        )
        stats.append(rec)
        result = assessment(
            models[q], trials, [r["case"] for r in roster[q]], cfg["goal"]
        )
        for entry, grade in zip(roster[q], result, strict=True):
            rows.append(
                dict(
                    entry,
                    policy=name,
                    **{k: v for k, v in grade.items() if k != "case"},
                )
            )
        del trials, act
    timing = dict(
        seconds=time.perf_counter() - t,
        policy=name,
        workers=workers,
        chunk=chunk,
        shards=shards,
    )
    timing.update(
        {
            k: sum(s[k] for s in stats)
            for k in ("setup_s", "physics_s", "inference_s", "steps", "decisions")
        }
    )
    return rows, timing


def run_panels(a, run):
    t = time.perf_counter()
    torch.set_num_threads(1)
    if len({name for name, _ in a.policy}) != len(a.policy) or any(
        not name.replace("-", "").isalnum() for name, _ in a.policy
    ):
        raise ValueError("Unique policy names required")
    held = bool(set(a.splits) & set(BLIND))
    allowed = BLIND if a.final else ("train", *correction_roster()) + CHECK
    if a.final != held or set(a.splits) - set(allowed):
        raise ValueError("Separate blind and development evaluations explicitly")
    actor, cfg, _ = load(Path(a.policy[0][1]), a.archive)
    pop = Population(a.archive, a.web, a.cache, a.workers)
    batch = collect(pop, cfg, a.splits, a.angles)
    state = dict(
        setup_s=time.perf_counter() - t,
        conditions=len(batch[0]),
        checkpoints={n: sha(Path(f)) for n, f in a.policy},
        blind=a.final,
        reports=[],
        timing=[],
    )
    run.json("protocol.json", state)
    print("prepared", len(batch[0]), round(state["setup_s"], 3), flush=True)
    for i, (name, path) in enumerate(a.policy):
        if i:
            actor, current, _ = load(Path(path), a.archive)
            if any(
                current[k] != cfg[k]
                for k in ("inputs", "conditions", "goal", "block", "period")
            ):
                raise ValueError("Policy split or model mismatch")
        if sha(Path(path)) != state["checkpoints"][name]:
            raise ValueError("Checkpoint changed after enrollment")
        rows, timing = bench(
            actor,
            cfg,
            batch,
            workers=a.threads,
            device=a.device,
            name=name,
            chunk=a.chunk,
            shards=a.shards,
        )
        agg = summarize(rows)
        run.csv(name + ".csv", rows)
        state["reports"].extend(agg)
        state["timing"].append(timing)
        state["elapsed_s"] = time.perf_counter() - t
        run.json("results.json", state, replace=True)
        print(
            name,
            round(timing["seconds"], 2),
            [(r["split"], r["angle"], r["hits"], r["n"], r["deep"]) for r in agg],
            flush=True,
        )
        del actor


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--policy", nargs=2, action="append", required=True)
    p.add_argument("--final", action="store_true")
    p.add_argument("--splits", nargs="+", default=["train", "rollin", *CHECK])
    p.add_argument("--angles", nargs="+", type=float, default=[25.0])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    with workdir(a.out) as run:
        run_panels(a, run)
