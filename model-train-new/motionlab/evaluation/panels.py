"""Build validation panels independently of the policy update loop."""

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from motionlab.data.cohort import digest, evaluation, labels, original, partitions, training
from motionlab.data.artifacts import write_csv
from motionlab.evaluation import evaluate_set
from motionlab.models.policies import load_policy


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


def validation_cases(split, seen):
    if split == "train_broad":
        # Report all 256 even when the geometry screen excluded some from PPO.
        return partitions()["broad"]
    if split in ("train64", "train256"):
        return training(labels(original()), int(split[5:]))
    return evaluation(split, seen)


def validation_partition(cases, index, workers):
    """Balanced contiguous ranges reuse the same compiled body across widths."""
    n = sum(len(ww) for _, ww in cases)
    if not 0 <= index < workers <= n:
        raise ValueError("Invalid validation worker")
    a, b = index * n // workers, (index + 1) * n // workers
    result = []
    for s, widths in cases:
        subset = widths[max(0, a) : max(0, b)]
        if subset:
            result.append((s, subset))
        a -= len(widths)
        b -= len(widths)
    return result


def validate(weights, web, output, split, workers=1):
    """Disjoint native simulations. Merge only complete per-condition panels."""

    if not weights:
        raise ValueError("At least one evaluation policy required")
    if output.exists():
        raise FileExistsError(output)
    order = labels(validation_cases(split, set()))
    if workers < 1 or workers > len(order):
        raise ValueError("Use at most one worker per case")
    if workers == 1:
        return _validate(weights, web, output, split, 0, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        tasks = [
            pool.submit(
                _validate, weights, web, Path(tmp) / f"{i}.csv", split, i, workers
            )
            for i in range(workers)
        ]
        found = [row for task in tasks for row in task.result()]
    rows = {(r["case"], r["policy"]): r for r in found}
    if len(rows) != len(found) or len(rows) != len(order) * len(weights):
        raise ValueError("Missing or duplicate evaluation")
    merged = [rows[k, name] for k in order for name, _ in weights]
    write_csv(output, merged)
    return merged


def _validate(weights, web, output, split, index, workers):
    base = None
    torch.set_num_threads(1)
    models = []
    seen = set()
    for name, path in weights:
        policy, meta = load_policy(path)
        if meta.get("cohort", digest()) != digest():
            raise ValueError("Different split in checkpoint")
        if models and any(
            meta[k] != base[k] for k in ("period", "block", "goal", "mujoco")
        ):
            raise ValueError("Incompatible tasks")
        if not models:
            base = meta
        training(meta["conditions"], 1024)
        seen.update(meta["conditions"])
        seen.update(meta.get("rl_conditions", []))
        models.append((name, policy.eval().requires_grad_(False)))
    if len({name for name, _ in models}) != len(models):
        raise ValueError("Use distinct model labels")
    cases = validation_partition(validation_cases(split, seen), index, workers)
    if output.exists():
        raise FileExistsError(output)
    return evaluate_set(
        models,
        {**base, "rl_conditions": sorted(seen)},
        web,
        output,
        cases,
        [],
        0.0,
        held=split not in ("anchor", "train64", "train256", "train_broad"),
    )


def check_metadata(meta):
    """Single eligibility and split check for scalar and resident evaluation."""
    if (
        meta["cohort"] != digest()
        or meta["period"] != 461
        or meta["block"] != 4
        or meta["goal"] != 400
    ):
        raise ValueError("Wrong study checkpoint")
    conditions = tuple(meta["conditions"])
    rl = tuple(meta.get("rl_conditions", ()))
    if set(labels(partitions()["dev"])).intersection(conditions + rl):
        raise ValueError("Contaminated development split")
    return conditions, rl


def run_part(weights, web, path, parts):
    torch.set_num_threads(1)
    policies = []
    base = None
    for name, file in weights:
        net, info = load_policy(file)
        signature = check_metadata(info)
        if base is None:
            base = info
            expected = signature
        elif expected != signature:
            raise ValueError("Compare matched training histories within a panel")
        policies.append((name, net.eval().requires_grad_(False)))
    return evaluate_set(policies, base, web, path, parts, [], 0.0)


def evaluate_panel(web, weights, split, out, workers):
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
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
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
