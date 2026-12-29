"""Jointly qualify disjoint learned technique readouts on training subjects only."""

import argparse
import csv
import json
from pathlib import Path
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from .fresh import save, policy_record
from .evaluation import load
from .panels import collect, bench, summarize
from .population import Population
from .protect import direction, accepted


def choose(records, groups, scales):
    if (
        not scales
        or scales[0] != 0
        or len(records) != len(scales)
        or scales != sorted(set(scales))
    ):
        raise ValueError("Missing original or duplicate fraction")
    if any(len(v) != len(groups) for v in records):
        raise ValueError("Incomplete panel")
    result = []
    base = records[0]
    for g in sorted(set(groups)):
        ids = [i for i, z in enumerate(groups) if z == g]
        win = 0
        active = 0.0
        for fraction, trial in zip(scales, records, strict=True):
            before = {i for i in ids if base[i]}
            after = {i for i in ids if trial[i]}
            if not before - after and len(after - before) > win:
                win = len(after - before)
                active = fraction
        result.append(active)
    return result


def maps(net):
    k = net.body.response
    physical = net.response_map.view(-1, len(k), net.response_map.shape[1])[
        ..., -k.shape[1] :
    ]
    return torch.cat([k[None], physical + k[None]], dim=0)


@torch.no_grad()
def merge(old, new, steps):
    a = maps(old)
    b = maps(new)
    f = a.new_tensor(steps)[:, None, None]
    if len(f) != len(a) or not torch.isfinite(f).all() or ((f < 0) | (f > 1)).any():
        raise ValueError("Invalid feedback interpolation")
    blend = torch.lerp(a, b, f)
    old.body.response.copy_(blend[0])
    target = old.response_map.view(len(blend) - 1, len(blend[0]), -1)
    target[..., -blend.shape[-1] :].copy_(blend[1:] - blend[:1])
    torch.testing.assert_close(maps(old), blend, rtol=1.0e-10, atol=1.0e-10)


@torch.no_grad()
def main(a, run):
    torch.set_num_threads(1)
    info = json.loads((a.table / "results.json").read_text())
    if sha(a.base) != info["base"] or sha(a.target) != info["trial"]:
        raise ValueError("Weight mismatch")
    old, cfg, _ = load(a.base, a.archive)
    trial, meta, _ = load(a.target, a.archive)
    direction(old, trial)
    pop = Population(a.archive, a.web, a.cache)
    batch = collect(pop, cfg, ["train", "rollin"], [25.0])
    ids = old.gate.predict(torch.as_tensor(batch[3])).tolist()
    expected = [r["reset"] for r in batch[2]]
    records = []
    scales = []
    files = []
    for i, item in enumerate(info["scores"]):
        path = a.table / f"fraction-{i}.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if [r["reset"] for r in rows] != expected or [r["case"] for r in rows] != [
            r["case"] for r in batch[2]
        ]:
            raise ValueError("Reordered or inadmissible training panel")
        files.append(sha(path))
        records.append([int(r["atg_contact"]) for r in rows])
        scales.append(item["scale"])
    selected = choose(records, ids, scales)
    merge(old.net, trial.net, selected)
    rows, timing = bench(old, cfg, batch, chunk=72, name="S")
    new, lost = accepted(
        [dict(r, atg_contact=b) for r, b in zip(batch[2], records[0], strict=True)],
        rows,
    )
    manifest = dict(
        behavior=info["base"],
        update=info["trial"],
        tables=files,
        steps=selected,
        new=new,
        lost=lost,
        scores=summarize(rows),
        seconds=timing["seconds"],
    )
    run.csv("check.csv", rows)
    if new and not lost:
        checkpoint = policy_record(old, dict(meta, train_backtrack=manifest.copy()))
        manifest["policy"] = save(run, "policy.pt", checkpoint)
    print(manifest, flush=True)
    run.json("report.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("web", "archive", "base", "target", "table", "cache", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with workdir(args.out, peak=256 * MIB) as run:
        main(args, run)
