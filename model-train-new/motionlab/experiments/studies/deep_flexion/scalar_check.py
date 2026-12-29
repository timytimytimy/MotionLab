"""Re-evaluate every changed verdict one subject at a time, with no projection cache."""

import argparse
import hashlib
from pathlib import Path
import time

import torch

from motionlab.body.anatomy import key
from motionlab.data.artifacts import sha
from motionlab.evaluation.metrics import simulate
from motionlab.experiments.workspace import workdir
from .closure import grade
from .evaluation import load, panel as subjects
from .factorial_report import matched, panel, read
from .population import Population
from .technique import measurements
from .transfer_batch import unseen


@torch.no_grad()
def check(a, run):
    torch.set_num_threads(1)
    start = time.monotonic()
    pop = Population(a.archive, a.web, a.cache, workers=1)
    base, meta, _ = load(a.weights, a.archive)
    baseline = sha(a.weights)
    tasks = {}
    for folder in a.panels:
        loc = a.root / folder
        proto = read(loc / "protocol.json")
        if proto["baseline"] != baseline or (loc / ".active").exists():
            raise ValueError("Need a closed evaluation with the correct baseline")
        old = panel(
            loc / "base.csv" if proto["blind"] else a.root / "76-baseline" / "F6.csv"
        )
        results = read(loc / "results.json")
        if sorted(r["policy"] for r in results) != sorted(proto["arms"]):
            raise ValueError("Incomplete panel")
        for record in results:
            name = record["policy"]
            if name == "base":
                continue
            for first, second in matched(old, panel(loc / (name + ".csv"))):
                if first["atg_contact"] != second["atg_contact"]:
                    for candidate, ref, digest in (
                        ("base", first, baseline),
                        (name, second, record["digest"]),
                    ):
                        tasks[candidate, ref["reset"]] = ref, digest, proto["blind"]
    rows = []
    current = None
    for candidate, reset in sorted(tasks):
        ref, digest, held = tasks[candidate, reset]
        if candidate != current:
            if candidate == "base":
                actor = base
            else:
                path = a.root / candidate / "policy.pt"
                if sha(path) != digest:
                    raise ValueError("Different evaluated weights")
                actor, _, _ = load(path, a.archive)
            current = candidate
        choices = unseen() if held else subjects(ref["split"], meta)
        pick = [(s, ws) for s, ws in choices if ref["case"] in {key(w, s) for w in ws}]
        if len(pick) != 1:
            raise ValueError("Missing reset roster")
        m, x, tags, c = pop.setup(pick, pitch=float(ref["angle"]))
        i = tags.index(ref["case"])
        if hashlib.sha256(x[i]).hexdigest() != reset:
            raise ValueError("Initial state drift")
        act = actor.controller(measurements(actor, m, x, c)[i])
        trial = simulate(m[i], x[i], act, meta["block"], meta["period"])
        row = grade(m[i], trial, meta["goal"])
        rows.append(
            dict(
                name=candidate,
                case=ref["case"],
                angle=ref["angle"],
                split=ref["split"],
                reference=int(ref["atg_contact"]),
                actual=int(row["atg_contact"]),
                batch_failure=ref["first_failure"],
                scalar_failure=row["first_failure"],
                batch_ticks=ref["uninterrupted_ticks"],
                scalar_ticks=row["uninterrupted_ticks"],
                peak_delta_mm=abs(
                    row["physical_prefix_peak_mm"]
                    - float(ref["physical_prefix_peak_mm"])
                ),
            )
        )
    run.csv("scalar.csv", rows)
    mismatched = sum(r["reference"] != r["actual"] for r in rows)
    summary = dict(
        count=len(rows),
        mismatched=mismatched,
        time_s=time.monotonic() - start,
        panels=a.panels,
    )
    run.json("results.json", summary)
    print(summary, flush=True)
    if mismatched:
        raise ValueError("Review near-threshold rows before adoption")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for keyname in ("web", "archive", "weights", "cache", "root", "out"):
        p.add_argument(keyname, type=Path)
    p.add_argument("--panels", nargs="+", required=True)
    a = p.parse_args()
    with workdir(a.out) as run:
        check(a, run)
