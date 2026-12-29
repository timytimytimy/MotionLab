"""Prepare starting bodies and stable resets. Does not open test trajectories or fit models."""

from pathlib import Path
import argparse
import hashlib
import time

import torch

from motionlab.infra.preparation import prepare_chunks
from motionlab.infra.model_cache import binary
from motionlab.infra.storage import check_space, GiB
from motionlab.experiments.workspace import workdir
from .cohort import groups, CHECK, TRAIN, BLIND
from .population import Population
from .evaluation import panel, load


def prepare(archive, web, cache):
    global store
    torch.set_num_threads(1)
    store = Population(archive, web, cache, workers=1)


def item(job):
    shape, widths, angles = job
    check_space(store.cache, 64 << 20, 10 * GiB)
    t = time.perf_counter()
    records = []
    for pitch in angles:
        models, x, cases, c = store.setup([(shape, widths)], pitch=pitch)
        records.append(
            dict(
                angle=pitch,
                reset=hashlib.sha256(x).hexdigest(),
                measurement=hashlib.sha256(c).hexdigest(),
            )
        )
    sig = hashlib.sha256(binary(models[0])).hexdigest()
    store.bodies.pop(shape)
    store.starts.clear()
    return dict(
        cases=cases, hash=sig, settings=records, seconds=time.perf_counter() - t
    )


def prepare_cases(archive, web, cache, choices, angles, workers):
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [(s, ws, angles) for s, ws in choices]
    return list(prepare_chunks(jobs, item, prepare, (archive, web, cache), workers))


def main(a, run):
    torch.set_num_threads(1)
    cases = []
    if not a.splits or len(set(a.splits)) != len(a.splits):
        raise ValueError("Empty or repeated panels")
    for split in a.splits:
        if a.final:
            if split not in BLIND:
                raise ValueError("Only blind panels in final preparation")
            cases.extend(groups(split))
        elif split == "train":
            _, cfg, _ = load(a.weights, a.archive)
            cases.extend(panel("train", cfg))
        elif split in CHECK + TRAIN + ("extended",):
            cases.extend(groups(split))
        else:
            raise ValueError("Reserved panels cannot be prepared here")
    start = time.perf_counter()
    logs = prepare_cases(a.archive, a.web, a.cache, cases, a.angles, a.workers)
    stats = dict(
        setup_s=time.perf_counter() - start,
        bodies=len(cases),
        conditions=sum(len(ws) * len(a.angles) for _, ws in cases),
    )
    print(stats, flush=True)
    run.json("cases.json", logs)
    if a.verify is not None:
        ref = Population(a.archive, a.web, a.verify)
        for pitch in a.angles:
            begin = time.perf_counter()
            m, x, _, c = ref.setup(cases, pitch=pitch)
            off = 0
            for row in logs:
                end = off + len(row["cases"])
                record = next(r for r in row["settings"] if r["angle"] == pitch)
                if (
                    hashlib.sha256(binary(m[off])).hexdigest() != row["hash"]
                    or hashlib.sha256(x[off:end]).hexdigest() != record["reset"]
                    or hashlib.sha256(c[off:end]).hexdigest() != record["measurement"]
                ):
                    raise ValueError("Mismatch in preparation")
                off = end
            stats["verified"] = off
            stats["compare_s"] = time.perf_counter() - begin
        print("verified", stats, flush=True)
    run.json("timing.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--weights", type=Path)
    p.add_argument("--final", action="store_true")
    p.add_argument("--angles", nargs="+", type=float, default=[25.0])
    p.add_argument("--splits", nargs="+", default=["rollin"])
    a = p.parse_args()
    with workdir(a.out) as run:
        main(a, run)
