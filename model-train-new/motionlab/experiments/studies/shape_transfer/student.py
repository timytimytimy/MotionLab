"""Train a single conditional recurrent network and score independent episodes."""

import argparse
import csv
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.body.physics import mj
from motionlab.body.resets import load_starts
from motionlab.body.subjects import Shape, build
from motionlab.data.artifacts import sha, save, store, write_csv
from motionlab.data.cohort import labels, latin
from motionlab.data.examples import admitted
from motionlab.evaluation.metrics import result, simulate
from motionlab.experiments.guided import load_controller, BLOCK, PERIOD
from motionlab.experiments.scratch import revision
from motionlab.models.policies import load_policy
from motionlab.training.conditioning import fit
from .transfer import cases, check_target


def parse(tag):
    w, *s = map(float, tag.split("-"))
    return Shape(*s), int(w)


def group(tags):
    groups = {}
    for tag in tags:
        s, w = parse(tag)
        groups.setdefault(s, []).append(w)
    return list(groups.items())


def samples(web, weights, folders):
    m, x, policy, meta = load_controller(web, weights)
    anchor = simulate(m, x, policy, BLOCK, PERIOD)
    data = [admitted(m, anchor, 400, BLOCK)]
    tags = ["350-1-1-1"]
    history = []
    reserved = set(
        sum((labels(cases(split)) for split in ("held", "validation", "outer")), [])
    )
    for directory in folders:
        with (directory / "evaluation.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            tag = row["case"]
            if not int(row["success"]):
                continue
            f = directory / (tag + ".npz")
            if tag in reserved:
                raise ValueError("Held-out condition cannot train the policy")
            if tag in tags:
                continue
            with np.load(f, allow_pickle=False) as archive:
                demo = tuple(archive[k] for k in ("condition", "states", "control"))
            if not all(
                a.shape == b.shape and np.isfinite(b).all()
                for a, b in zip(data[0], demo, strict=True)
            ):
                raise ValueError("Invalid verified exercise")
            if (
                (demo[2] < 0).any()
                or (demo[2] > 1).any()
                or abs(demo[0][0] * 1000 - parse(tag)[1]) > 0.5
            ):
                raise ValueError("Incompatible condition or command range")
            data.append(demo)
            tags.append(tag)
            history.append(dict(case=tag, source=str(f), data=sha(f)))
    return data, tags, history


def panel(name, trained):
    if name == "train":
        return group(trained)
    if name == "near":
        return [(Shape(), [327, 343, 357, 373])] + [
            (
                Shape(*np.round(1 + (np.asarray(s.values()) - 1) * 0.2, 5)),
                [339, 350, 361],
            )
            for s in latin(4, 64132)
        ]
    return cases(name)


def assess(web, weights, cache, splits, out, *, save_trace=False):
    net, meta = load_policy(weights)
    net.eval()
    src = build()
    known = set(meta["conditions"])
    rows = []
    for split in splits:
        for s, widths in panel(split, meta["conditions"]):
            m = src if s == Shape() else build(s)
            check_target(src, m)
            starts, conditions = load_starts(
                m, web, widths, s, "cpu", torch.float64, cache
            )
            for w, x, c in zip(widths, starts.numpy(), conditions.numpy(), strict=True):
                tag = key(w, s)
                if split in ("held", "validation", "outer", "near") and tag in known:
                    raise ValueError("Overlap with training")
                begin = time.perf_counter()
                run = simulate(m, x, net.controller(c), BLOCK, PERIOD)
                dt = time.perf_counter() - begin
                grade = result(m, run, 400)
                rows.append(
                    dict(
                        split=split,
                        case=tag,
                        trained=int(tag in known),
                        actual_mm=c[0] * 1000,
                        **grade,
                        seconds=dt,
                    )
                )
                if save_trace and grade["success"]:
                    np.savez_compressed(out.parent / (tag + ".npz"), **run)
                write_csv(out, rows)
                print(
                    split,
                    tag,
                    grade["success"],
                    round(grade["physical_prefix_peak_mm"], 2),
                    grade["uninterrupted_ticks"],
                    grade["first_failure"],
                    flush=True,
                )
    return rows


def execute(a):
    torch.set_num_threads(1)
    start = time.perf_counter()
    if a.check is not None:
        a.out.mkdir(parents=True, exist_ok=False)
        return assess(
            a.web,
            a.check,
            a.cache,
            a.panels,
            a.out / "evaluation.csv",
            save_trace=a.traces,
        )
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / ".active").touch()
    data, tags, history = samples(a.web, a.weights, a.teachers)
    config = dict(
        command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        revision=revision(),
        seed=a.seed,
        mode=a.mode,
        source=sha(a.weights),
        inputs=history,
        conditions=tags,
        panels=a.panels,
        environment=dict(
            mujoco=mj.__version__, numpy=np.__version__, torch=torch.__version__
        ),
    )
    store(a.out / "config.json", config)
    t = time.perf_counter()
    smooth = a.mode == "smooth"
    net, meta = fit(
        a.weights,
        data,
        seed=a.seed,
        hinges=a.mode == "hinges",
        dim=768 if smooth else 96,
        lengthscales=(0.040, 0.010, 0.006, 0.009) if smooth else None,
        cutoff=a.cutoff,
    )
    if a.mode in ("joint", "feedback", "recurrent"):
        from .shared import learn

        with (a.out / "training.jsonl").open("x") as log:
            net, meta, tags = learn(a, net, meta, data, tags, group, log)
    cost = time.perf_counter() - t
    meta.update(conditions=tags, inputs=history)
    path = a.out / "policy.pt"
    save(dict(state=net.state_dict(), **meta), path)
    with (a.out / "curve.jsonl").open("x") as f:
        print(
            json.dumps(
                dict(
                    cases=len(data),
                    rank=meta["rank"],
                    fit_max=meta["fit_max"],
                    train_s=cost,
                )
            ),
            file=f,
        )
    print("fit", len(data), meta["fit_max"], cost, flush=True)
    ev = time.perf_counter()
    rows = assess(
        a.web, path, a.cache, a.panels, a.out / "evaluation.csv", save_trace=a.traces
    )
    summary = dict(
        policy=sha(path),
        fit_s=cost,
        verify_s=time.perf_counter() - ev,
        wall_s=time.perf_counter() - start,
        steps=5 * sum(r["attempt_ticks"] for r in rows),
        record={},
    )
    for split in a.panels:
        active = [r for r in rows if r["split"] == split]
        summary["record"][split] = [sum(r["success"] for r in active), len(active)]
    store(a.out / "summary.json", summary)
    print(summary, flush=True)
    store(
        a.out / "decision.json",
        dict(
            closed=True,
            dependencies_checked=True,
            revision=config["revision"],
            command=config["command"],
            environment=config["environment"],
            seed=a.seed,
            inputs=[config["source"], *history],
            decision="review",
            conclusion="Hold through paired evaluation. " + str(summary["record"]),
            outputs={"policy.pt": summary["policy"]},
            best="policy.pt",
            protect=[],
        ),
    )
    (a.out / ".active").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--teachers", nargs="+", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--panels", nargs="+", default=["train", "near", "diagnosis"])
    p.add_argument(
        "--mode",
        choices=("sine", "hinges", "smooth", "joint", "feedback", "recurrent"),
        default="hinges",
    )
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/64/resets"))
    p.add_argument("--traces", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--probes", type=Path)
    p.add_argument("--design", default="all")
    p.add_argument("--ridge", type=float, default=0.005)
    p.add_argument("--prior", type=float, default=0.15)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--order", type=int, choices=[1, 2], default=2)
    p.add_argument("--feedback-ridge", type=float, default=0.015)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--cutoff", type=float, default=1e-8)
    execute(p.parse_args())
