"""Independent, noiseless native evaluations as soon as each enrolled policy is ready."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

from motionlab.body.foot_axis import toe_axis
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from .cohort import CHECK
from .evaluation import load
from .panels import collect, bench, summarize
from .population import Population
from .transfer_batch import unseen


def held(pop):
    data = []
    for angle in (25.0, 26.0):
        models, x, tags, c = pop.setup(unseen(), pitch=angle)
        roster = []
        for i, (m, state, name) in enumerate(zip(models, x, tags, strict=True)):
            r, l = toe_axis(m, state)
            roster.append(
                dict(
                    case=name,
                    angle=angle,
                    axis_r=r,
                    axis_l=l,
                    split=f"new{i//24}",
                    reset=hashlib.sha256(state).hexdigest(),
                )
            )
        data.append((models, x, roster, c))
    import numpy as np

    m, x, r, c = zip(*data, strict=True)
    return sum(m, []), np.concatenate(x), sum(r, []), np.concatenate(c)


def evaluate(a, run):
    start = time.monotonic()
    torch.set_num_threads(1)
    pop = Population(a.archive, a.web, a.cache, workers=8)
    actor, meta, _ = load(a.weights, a.archive)
    batch = (
        held(pop)
        if a.blind
        else collect(pop, meta, ["train", "rollin", "extended", *CHECK], [25.0])
    )
    protocol = dict(
        baseline=sha(a.weights),
        cases=len(batch[0]),
        arms=a.arms,
        blind=a.blind,
        setup_s=time.monotonic() - start,
        device="cpu",
        threads=a.threads,
    )
    run.json("protocol.json", protocol)
    print("ready", protocol, flush=True)
    done = []
    pending = list(a.arms)
    if len(set(pending)) != len(pending):
        raise ValueError("Duplicate arm")
    while pending:
        ready = False
        for name in pending.copy():
            parent = a.root / name
            path = parent / "policy.pt"
            if name == "base":
                path = a.weights
            else:
                if (parent / ".active").exists() or not (
                    parent / "summary.json"
                ).exists():
                    continue
                if (
                    sha(path)
                    != json.loads((parent / "summary.json").read_text())["policy"]
                ):
                    raise ValueError("Changed policy")
                if (
                    json.loads((parent / "config.json").read_text())["base"]
                    != protocol["baseline"]
                ):
                    raise ValueError("Unpaired enrollment")
            actor, cfg, _ = load(path, a.archive)
            if any(
                cfg[k] != meta[k]
                for k in ("inputs", "conditions", "period", "block", "goal")
            ):
                raise ValueError("Task mismatch")
            rows, timing = bench(
                actor,
                cfg,
                batch,
                name=name,
                workers=a.threads,
                device="cpu",
                chunk=96,
                shards=4,
            )
            run.csv(name + ".csv", rows)
            done.append(
                dict(
                    policy=name,
                    digest=sha(path),
                    scores=summarize(rows),
                    elapsed_s=time.monotonic() - start,
                    timing=timing,
                )
            )
            run.json("results.json", done, replace=True)
            print(
                name,
                round(timing["seconds"], 2),
                [
                    (r["split"], r["angle"], r["hits"], r["n"])
                    for r in done[-1]["scores"]
                ],
                flush=True,
            )
            pending.remove(name)
            ready = True
        if not ready:
            if time.monotonic() - start > a.timeout:
                raise TimeoutError(str(pending))
            time.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("web", "archive", "weights", "cache", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--threads", type=int, default=17)
    p.add_argument("--timeout", type=float, default=3600)
    args = p.parse_args()
    with workdir(args.out) as session:
        evaluate(args, session)
