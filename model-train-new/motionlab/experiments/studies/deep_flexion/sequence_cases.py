"""Training-only sequences and prospective physical panels for the 354-actuator body."""

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import argparse

import numpy as np

from motionlab.body.foot_axis import toe_axis
from motionlab.body.physics import tangent
from motionlab.body.subjects import Shape
from motionlab.experiments.workspace import workdir
from .cohort import strata, groups, TRAIN, BLIND, CHECK
from .fresh import teachers
from .population import Population
from .transfer_batch import balanced, unseen

WIDTHS = [427, 450, 472]
YAW = [25.0, 26.5]


def prospective():
    rows = sum(
        (
            strata(4, 77051 + i, s, WIDTHS)
            for i, s in enumerate((0.16, 0.32, 0.55, 1.0))
        ),
        [],
    )
    other = {s for k in (*TRAIN, *CHECK, *BLIND, "extended") for s, _ in groups(k)}
    other.update(s for s, _ in unseen())
    if len({s for s, _ in rows} - other) != len(rows):
        raise ValueError("A held-out person was previously used")
    return rows


def known(keys):
    return [
        (Shape(*map(float, k.split("-")[1:])), WIDTHS)
        for k in keys
        if k.startswith("450-")
    ][:8]


def six(m, x, c):
    return np.column_stack((c, [toe_axis(b, y) for b, y in zip(m, x, strict=True)]))


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


@dataclass
class Cases:
    models: list
    initial: np.ndarray
    keys: list
    condition: np.ndarray
    split: list

    def subset(self, ids):
        return Cases(
            [self.models[i] for i in ids],
            self.initial[ids],
            [self.keys[i] for i in ids],
            self.condition[ids],
            [self.split[i] for i in ids],
        )

    @staticmethod
    def join(batches):
        return Cases(
            sum([p.models for p in batches], []),
            np.concatenate([p.initial for p in batches]),
            sum([p.keys for p in batches], []),
            np.concatenate([p.condition for p in batches]),
            sum([p.split for p in batches], []),
        )


def setup(pop, roster, label, pitch=25.0):
    models, x, names, c = pop.setup(roster, pitch=pitch)
    return Cases(models, x, list(names), six(models, x, c), [label] * len(names))


def evaluation(pop, label, keys, x):
    if label == "holdout":
        batches = []
        for subjects, seen in ((known(keys), True), (prospective(), False)):
            for angle in YAW:
                b = setup(pop, subjects, label, angle)
                for i, k in enumerate(b.keys):
                    w = int(k.split("-")[0])
                    b.split[i] = (
                        "-".join(
                            [
                                s
                                for s, changed in (
                                    ("body", not seen),
                                    ("width", w != 450),
                                    ("angle", angle != 25),
                                )
                                if changed
                            ]
                        )
                        or "known"
                    )
                batches.append(b)
        return Cases.join(batches)
    if label == "ppo":
        return setup(pop, balanced(), label)
    if label == "dev":
        return setup(pop, groups("blend") + groups("far"), label)
    if label == "saved":
        from motionlab.body.anatomy import measurements
        from motionlab.infra.preparation import prepared

        shapes = [Shape(*map(float, k.split("-")[1:])) for k in keys]
        missing = list(dict.fromkeys(s for s in shapes if s not in pop.bodies))
        if missing:
            pop.bodies.update(
                zip(missing, prepared(missing, pop.build, pop.workers), strict=True)
            )
        models = [pop.bodies[s] for s in shapes]
        init = x[:, 0].copy()
        c = [measurements(m, y) for m, y in zip(models, init, strict=True)]
        return Cases(
            models, init, list(keys), six(models, init, c), [label] * len(keys)
        )
    raise ValueError(label)


def prepare(a, run):
    from .warm import prepare_cases

    t0 = perf_counter()
    data = teachers(a.inputs, a.archive)
    tags = data.info["conditions"]
    c, x, u = map(np.stack, zip(*data.demos, strict=True))
    p = Population(a.archive, a.web, a.cache)
    v, q = tangent(data.model)
    indices = np.r_[
        q, data.model.nq + v, np.arange(data.model.nu) + data.model.nq + data.model.nv
    ]
    if indices.shape != (429,) or len(tags) != 70 or u.shape != (70, 116, 354):
        raise ValueError("Unexpected task or supervision")
    b = evaluation(p, "saved", tags, x)
    if not np.allclose(c, b.condition[:, :4], atol=1e-10, rtol=0):
        raise ValueError("Inconsistent segments or stance")
    run.arrays("training.npz", x=x, u=u, condition=b.condition, indices=indices)
    duration = perf_counter() - t0
    settings = dict(
        tags=tags,
        states=digest(x),
        actions=digest(u),
        physical=data.info["inputs"],
        sources=data.info["sources"],
        setup_s=duration,
        conditions=digest(b.condition),
    )
    run.json("source.json", settings)
    print("prepared", len(tags), duration, flush=True)
    if a.warm:
        if len(known(tags)) != 8:
            raise ValueError("Incomplete known body comparison")
        t1 = perf_counter()
        warm = prepare_cases(
            a.archive, a.web, a.cache, known(tags) + prospective(), YAW, a.workers
        )
        run.json("reset.json", dict(rows=warm, setup_s=perf_counter() - t1))
        print("reset-only", len(warm), perf_counter() - t1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "inputs", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    with workdir(a.out, peak=128 << 20) as run:
        prepare(a, run)
