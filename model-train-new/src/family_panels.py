"""Paired native from-stand panels. Training, development and closed test are distinct."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deep_audit import write_csv
from family_cohort import digest, labels, partitions
from family_scale import validation_partition
from family_study import evaluate_set, load_policy


def panel(name):
    parts = partitions()
    old = parts["anchor"] + parts["additional"]
    if name == "axes":
        return parts["broad"][:6]
    if name == "other":
        return parts["broad"][6:] + parts["dev"]
    if name == "development":
        return old + parts["broad"] + parts["dev"]
    if name == "transfer":
        return old + parts["broad"][:6] + parts["dev"]
    if name == "inner":
        return old
    raise ValueError("Unknown training or development panel")


def run_part(weights, web, path, parts):
    torch.set_num_threads(1)
    policies = []
    base = None
    for name, file in weights:
        net, info = load_policy(file)
        if (
            info["cohort"] != digest()
            or info["period"] != 461
            or info["block"] != 4
            or info["goal"] != 400
        ):
            raise ValueError("Wrong study checkpoint")
        if set(labels(partitions()["dev"])).intersection(
            info["conditions"] + info.get("rl_conditions", [])
        ):
            raise ValueError("Contaminated development split")
        if base is None:
            base = info
        elif base["conditions"] != info["conditions"] or base.get(
            "rl_conditions", []
        ) != info.get("rl_conditions", []):
            raise ValueError("Compare matched training histories within a panel")
        policies.append((name, net.eval().requires_grad_(False)))
    return evaluate_set(policies, base, web, path, parts, [], 0.0)


def evaluate(web, weights, split, out, workers):
    start = time.monotonic()
    cases = panel(split)
    if out.exists() or not weights or len({n for n, f in weights}) != len(weights):
        raise ValueError("Provide distinct models and a new result file")
    if not 0 < workers <= len(labels(cases)):
        raise ValueError("Invalid workers")
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=out.parent) as td,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool,
    ):
        tasks = [
            pool.submit(
                run_part,
                weights,
                web,
                Path(td) / f"{i}.csv",
                validation_partition(cases, i, workers),
            )
            for i in range(workers)
        ]
        results = [row for t in tasks for row in t.result()]
    rows = {(r["policy"], r["case"]): r for r in results}
    if len(rows) != len(results) or len(rows) != len(labels(cases)) * len(weights):
        raise ValueError("Missing or repeated cases")
    for name, _ in weights:
        chosen = [rows[name, k] for k in labels(cases)]
        if any(r["sigma"] or r["noise_seed"] or not r["feedback"] for r in chosen):
            raise ValueError("Not clean evaluation")
        print(
            "completed",
            name,
            len(chosen),
            sum(r["success"] for r in chosen),
            time.monotonic() - start,
            flush=True,
        )
    write_csv(out, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("web", type=Path)
    cli.add_argument(
        "split", choices=("axes", "other", "transfer", "development", "inner")
    )
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", default=4, type=int)
    cli.add_argument("--model", nargs=2, action="append", required=True)
    args = cli.parse_args()
    evaluate(
        args.web,
        [(name, Path(f)) for name, f in args.model],
        args.split,
        args.out,
        args.workers,
    )
