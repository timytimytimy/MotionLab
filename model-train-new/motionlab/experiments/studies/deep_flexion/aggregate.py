"""Fit all physically qualified corrections jointly. One frozen behavior per cohort."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.training.grouped_response import grouped_response
from .evaluation import load
from .cohort import protocol
from .fresh import save, policy_record


def read_sources(paths, weights, cfg):
    seen = set()
    approved = set(protocol(cfg["condition"]["width"])["rollin"])
    tables = defaultdict(list)
    source = []
    for path in paths:
        file = path / "manifest.json"
        source.append(sha(file))
        doc = json.loads(file.read_text())
        if (
            not doc["complete"]
            or doc["teacher_forcing"]
            or doc["behavior"] != weights
            or doc["basis"] != cfg["sources"]
        ):
            raise ValueError("Unmatched on-policy corrections")
        if [r["style"] for r in doc["files"]] != list(range(len(cfg["sources"]))):
            raise ValueError("Incomplete feedback data")
        for record in doc["files"]:
            style = record["style"]
            tags = record["subjects"]
            if not set(tags) <= approved or len(set(tags)) != len(tags):
                raise ValueError("Body outside the train split")
            for angle in record["angles"]:
                for tag in tags:
                    key = angle, tag
                    if key in seen:
                        raise ValueError("Repeated exposure counted as new data")
                    seen.add(key)
            p = path / record["file"]
            if p.parent != path or sha(p) != record["sha"]:
                raise ValueError("Changed labels")
            with np.load(p, allow_pickle=False) as stream:
                i, lane, x, y, u = (
                    stream[k]
                    for k in ("decision", "lane", "sensor", "delta", "excitation")
                )
            if (
                len(i) != record["valid_labels"]
                or len(set(zip(i, lane, strict=True))) != len(i)
                or (lane < 0).any()
                or (lane >= len(tags) * len(record["angles"])).any()
                or (i < 0).any()
                or (i >= (cfg["period"] + cfg["block"] - 1) // cfg["block"]).any()
                or len(x) != len(i)
                or len(y) != len(i)
                or len(u) != len(i)
                or not np.isfinite(u).all()
                or np.any((u < 0) | (u > 1))
            ):
                raise ValueError("Invalid feedback shard")
            tables[style].append((i, lane % len(tags), x, y))
    return {
        k: tuple(np.concatenate(f) for f in zip(*v, strict=True))
        for k, v in tables.items()
    }, source


@torch.no_grad()
def codes(model, reference):
    state = None
    hidden = []
    for row in torch.as_tensor(
        reference, device=model.center.device, dtype=model.center.dtype
    ):
        _, state = model.observe(row, memory=state)
        hidden.append(state)
    return torch.stack(hidden)


@torch.no_grad()
def apply_delta(net, current, change):
    """Decode updated maps with one shared intercept and disjoint deviations."""
    relative = net.response_map.view(len(change) - 1, current.shape[-1], -1)
    w = net.body.response
    change = torch.as_tensor(change, device=w.device, dtype=w.dtype).flatten(2)
    delta = torch.linalg.pinv(current, rtol=1.0e-10) @ change
    if not torch.allclose(current @ delta, change, rtol=1.0e-7, atol=1.0e-7):
        raise ValueError("Unrepresentable correction")
    w.add_(delta[0])
    relative[:, :, -w.shape[1] :].add_(delta[1:] - delta[:1])


def regress(tables, count, n_steps):
    fits = []
    stats = []
    for label, table in sorted(tables.items()):
        i, sub, x, y = table
        values = []
        reg = []
        use = sub < count
        for t in range(n_steps):
            rows = use & (i == t)
            target, scale = grouped_response(x[rows], y[rows], sub[rows])
            values.append(target)
            reg.append(scale)
        stats.append(
            dict(
                style=label,
                accepted=int(use.sum()),
                nonzero=int(np.count_nonzero(reg)),
                gain=float(np.linalg.norm(values)),
            )
        )
        fits.append(np.stack(values))
    return np.stack(fits), stats


def main(a, run):
    torch.set_num_threads(1)
    start = time.perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    weights = sha(a.weights)
    data, sources = read_sources(a.rows, weights, cfg)
    if sha(a.nominal) != cfg["inputs"]["data"]:
        raise ValueError("Changed source trace")
    with np.load(a.nominal, allow_pickle=False) as f:
        h = codes(actor.body, f["states"][: -1 : cfg["block"]])
    base = actor.body.response.detach().clone()
    maps = actor.net.response_map.detach().clone()
    summary = dict(behavior=weights, inputs=sources, models=[])
    for count in a.sizes:
        start_fit = time.perf_counter()
        fits, stats = regress(data, count, len(h))
        with torch.no_grad():
            actor.body.response.copy_(base)
            actor.net.response_map.copy_(maps)
            apply_delta(actor.net, h, fits)
        meta = dict(sources=sources, behavior=weights, subjects=count, stats=stats)
        path = f"b{count}.pt"
        elapsed = time.perf_counter() - start_fit
        record = policy_record(actor, dict(cfg, corrections=meta))
        result = dict(
            file=path,
            fit_s=elapsed,
            stats=stats,
            labels=sum(r["accepted"] for r in stats),
        )
        result["sha"] = save(run, path, record)
        summary["models"].append(result)
        summary["elapsed_s"] = time.perf_counter() - start
        run.json("fit.json", summary, replace=True)
        print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "weights", "nominal", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--rows", nargs="+", required=True, type=Path)
    p.add_argument("--sizes", nargs="+", type=int, default=[6, 12, 24])
    a = p.parse_args()
    if not all(3 <= s <= 24 for s in a.sizes):
        p.error("Need 3 to 24 training bodies")
    with workdir(a.out, peak=256 * MIB) as run:
        main(a, run)
