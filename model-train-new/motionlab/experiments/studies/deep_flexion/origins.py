"""Separate an original reset from a new offline solve, with the policy held fixed."""

import argparse
import hashlib
from pathlib import Path
import torch
import numpy as np

from motionlab.experiments.workspace import workdir
from .evaluation import load
from .population import Population
from .panels import collect, bench, summarize
from .fresh import teachers


def main(a, run):
    torch.set_num_threads(1)
    data = teachers(a.inputs, a.archive)
    pop = Population(a.archive, a.inputs / "web-source", a.cache)
    batch = collect(pop, data.info, ["train"], [data.info["condition"]["pitch"]])
    m, x, roster, c = batch
    index = {
        tag: row for tag, row in zip(data.info["conditions"], data.demos, strict=True)
    }
    states = np.stack([index[r["case"]][1][0] for r in roster])
    params = np.stack([index[r["case"]][0] for r in roster])
    rows = [
        dict(
            r,
            reset=hashlib.sha256(s).hexdigest(),
            delta_q=float(abs(b[: m[0].nq] - s[: m[0].nq]).max()),
            delta_act=float(abs(b[-m[0].nu :] - s[-m[0].nu :]).max()),
        )
        for r, b, s in zip(roster, x, states, strict=True)
    ]
    logs = []
    for name, path in a.policy:
        agent, cfg, _ = load(Path(path), a.archive)
        if cfg["conditions"] != data.info["conditions"]:
            raise ValueError("Unrecognized policy")
        result, timing = bench(agent, cfg, (m, states, rows, params), name=name)
        entry = dict(timing=timing, diagnosis=summarize(result))
        run.csv(name + ".csv", result)
        print(name, entry, flush=True)
        logs.append(entry)
    run.json("summary.json", logs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "archive", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--policy", action="append", required=True, nargs=2)
    a = p.parse_args()
    with workdir(a.out) as run:
        main(a, run)
