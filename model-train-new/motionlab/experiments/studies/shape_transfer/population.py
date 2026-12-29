"""Fit a cohort by sharing measured short-horizon impulse responses.

Training only. Reference differences determine feature costs. No pose or
command from an inferred state is used to advance a validation episode.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from motionlab.body.resets import load_starts

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape, build
from motionlab.data.cohort import latin, labels
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.data.examples import provenance, admitted
from motionlab.evaluation.metrics import result
from motionlab.evaluation.validation import evaluate
from motionlab.training.trajectory_batch import Bundle
from .transfer import cases, check_target


def design(name):
    if name == "axes":
        a = np.diag([0.024, 0.014, 0.06])
        return [(Shape(), [340, 360, 320, 380, 290, 410])] + [
            (Shape(*map(float, row)), [350])
            for row in (1 + np.vstack([a, -a])).round(5)
        ]
    if name == "local":
        a = np.diag([0.010, 0.007, 0.025])
        return [(Shape(), [325, 375, 300, 400])] + [
            (Shape(*map(float, row)), [350])
            for row in (1 + np.vstack([a, -a])).round(5)
        ]
    if name == "mixed":
        # Independent strata on the four variables, plus matched stance changes.
        return [
            (Shape(*np.round(1 + (np.array(s.values()) - 1) * 0.4, 5)), [330, 350, 370])
            for s in latin(10, 64156)
        ]
    if name == "inner":
        return [(s, [325, 350, 375]) for s in latin(8, 64601)]
    raise ValueError(name)


def inputs(web, group, cache=None):
    protect = set(
        sum((labels(cases(split)) for split in ("held", "validation", "outer")), [])
    )
    if protect.intersection(labels(group)) or len(labels(group)) != len(
        set(labels(group))
    ):
        raise ValueError("Leaking or repeated conditions")
    models = []
    states = []
    tags = []
    anchor = build()
    for shape, widths in group:
        m = anchor if shape == Shape() else build(shape)
        check_target(anchor, m)
        starts, _ = load_starts(m, web, widths, shape, "cpu", torch.float64, cache)
        for width, x in zip(widths, starts.numpy(), strict=True):
            models.append(m)
            states.append(x)
            tags.append(key(width, shape))
    return models, np.array(states), tags


def execute(a):
    start = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    probe = a.probes / "responses.npz"
    with np.load(probe, allow_pickle=False) as f:
        ref = dict(f)
    if not 1 <= a.horizon <= ref["J"].shape[1]:
        raise ValueError("Bad horizon")
    models, states, tags = inputs(a.web, design(a.design), a.out.parent / "resets")
    obj = Bundle(models[0], ref, a.horizon, task_cost=a.task_cost)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    config.update(probes_sha=sha(probe), cases=tags)
    store(a.out / "config.json", config)
    with (a.out / "curve.jsonl").open("x") as log:

        def emit(i, steps, valid, prefix, y, y0):
            depth = (y0[:, obj.c + 2] - y[:, obj.c + 2]) * 1000
            rec = dict(
                i=i,
                steps=steps,
                active=int(valid.sum()),
                depth=depth.round(3).tolist(),
                prefixes=prefix.tolist(),
                elapsed=time.perf_counter() - start,
            )
            print(json.dumps(rec), file=log, flush=True)
            if i % 10 == 0 or i == 115:
                print(
                    i,
                    rec["active"],
                    np.round(depth, 1),
                    round(rec["elapsed"], 1),
                    flush=True,
                )

        actions, steps, prefix = obj.learn(
            models, states, a.threads, a.iterations, a.rate, a.reg, emit
        )
    learn = time.perf_counter()
    rows = []
    total = 0
    for lane, (m, x, name) in enumerate(zip(models, states, tags, strict=True)):
        n = int(min(sum(ref["ticks"]), prefix[lane] + 1))
        tape = np.repeat(actions[lane], ref["ticks"], axis=0)
        r = evaluate(
            dict(initial=x, period=len(tape)),
            lambda d, s, i: tape[i],
            1,
            m,
            max_steps=n,
        )
        total += len(r["metrics"]) * 5
        grade = result(m, r, 400)
        if grade["success"]:
            c, obs, u = admitted(m, r, 400, 4)
            np.savez_compressed(
                a.out / (name + ".npz"), condition=c, states=obs, control=u
            )
        q = r["states"][:, obj.out.qi[7:]]
        margins = np.minimum(q - obj.lo, obj.hi - q)
        joint = m.joint(obj.out.a.idx[margins.min(0).argmin()]).name
        info = dict(
            case=name,
            physics=provenance(m),
            closest=joint,
            margin=np.degrees(margins.min()),
            **grade,
        )
        rows.append(info)
        print(
            name,
            joint,
            grade["success"],
            grade["uninterrupted_ticks"],
            round(grade["physical_prefix_peak_mm"], 2),
            grade["first_failure"],
            flush=True,
        )
        write_csv(a.out / "evaluation.csv", rows)
    store(
        a.out / "summary.json",
        dict(
            success=sum(r["success"] for r in rows),
            total=len(rows),
            search_steps=steps,
            verify_steps=total,
            train_s=learn - start,
            verify_s=time.perf_counter() - learn,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "probes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--design", default="axes")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--rate", type=float, default=0.8)
    p.add_argument("--reg", type=float, default=4.0)
    p.add_argument("--task-cost", action="store_true")
    execute(p.parse_args())
