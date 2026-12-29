"""Training-only input redundancy and supervised gradient diagnostics."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from motionlab.training.sequences import imitation
from .direct import Demonstrations, read_actor
from .direct_correct import courses


def proxy(data):
    # This is an information diagnostic, not a controller. A complete body
    # belongs to one side only, even if it occurs at multiple stances.
    bodies = [k.split("-", 1)[1] for k in data.keys]
    people = list(dict.fromkeys(bodies))
    fold = set(people[::5])
    held = np.array([s in fold for s in bodies])
    act = data.x[:, :, data.index[-354:]]
    issued = data.u[:, :-1]
    now = act[:, 1:]
    previous = act[:, :-1]

    def prepare(x):
        return x[~held].ravel(), x[held].ravel()

    truth, target = prepare(issued)

    def item(estimate):
        d = abs(target - estimate)
        return dict(
            rmse=float(np.sqrt(np.mean(d * d))),
            mae=float(d.mean()),
            within_001=float((d < 0.001).mean()),
            p99=float(np.quantile(d, 0.99)),
        )

    measures = dict(raw=item(now[held].ravel()))
    for name, features in [("current", [now]), ("pair", [now, previous])]:
        x, y = map(np.column_stack, zip(*(prepare(f) for f in features), strict=True))
        # Use the same k=8 neighbours, with no muscle ID, timestamp or future.
        tree = cKDTree(x)
        ids = tree.query(y, k=8, workers=4)[1]
        measures[name] = item(truth[ids].mean(1))
    return dict(
        train_people=len(people) - len(fold),
        probe_people=len(fold),
        probe_sequences=int(held.sum()),
        n=len(target),
        **measures,
    )


def compare(model, base, extra):
    def grad(pool):
        batch = pool.select(torch.arange(pool.count, device=pool.device))
        model.zero_grad(set_to_none=True)
        loss = imitation(model, batch)
        loss.backward()
        g = torch.cat([p.grad.flatten() for p in model.parameters()])
        return g, float(loss.detach())

    x, normal = grad(base)
    y, recovery = grad(extra)
    return dict(
        original=normal,
        correction=recovery,
        loss_ratio=recovery / normal,
        gradient_ratio=float(y.norm() / x.norm()),
        cosine=float(torch.cosine_similarity(x, y, dim=0)),
        norm_a=float(x.norm()),
        norm_b=float(y.norm()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "branches", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--weights", nargs="+", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    data = Demonstrations(a.data)
    base, extra, _ = courses(data, [a.branches], "cpu", False)
    with workdir(a.out) as run:
        rows = []
        for path in a.weights:
            actor = read_actor(path, data, "cpu")
            row = dict(
                model=path.parent.name, weight=sha(path), **compare(actor, base, extra)
            )
            rows.append(row)
            print(row, flush=True)
        run.csv("gradients.csv", rows)
        report = proxy(data)
        print(report, flush=True)
        run.json("inputs.json", report)
