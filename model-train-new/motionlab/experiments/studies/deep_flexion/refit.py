"""Jointly train an initial-context readout from complete and independently certified movements."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from motionlab.training.extended_context import extend_static
from motionlab.models.initial_features import InitialFeatures
from motionlab.experiments.workspace import workdir, MIB
from motionlab.data.artifacts import sha
from motionlab.body.subjects import Shape
from .fresh import teachers, save, policy_record
from .population import Population
from .technique import measurements
from .aggregate import codes
from .evaluation import load
from .cohort import correction_roster
from .turnout import ANGLES


def read_batches(folders, cfg):
    roster = correction_roster()
    records = []
    seen = set()
    inventory = []
    for folder in folders:
        table = json.loads((folder / "summary.json").read_text())
        config = json.loads((folder / "parameters.json").read_text())
        allowed = set(roster[config.get("group", "rollin")])
        if config["measurements"] != cfg["inputs"]["measurements"] or [
            entry["style"] for entry in table["reports"]
        ] != [0, 1, 2]:
            raise ValueError("Mismatched measurement asset or incomplete input")
        for item in table["reports"]:
            g = item["style"]
            if cfg["sources"][g] != item["anchor"]:
                raise ValueError("Unrelated demonstration")
            if not item["accepted"]:
                continue
            p = folder / f"demonstrations-{g}.npz"
            if sha(p) != item["samples"]:
                raise ValueError("Modified supervision")
            with (folder / f"cases-{g}.csv").open() as file:
                rows = list(csv.DictReader(file))
            with np.load(p, allow_pickle=False) as data:
                d = dict(data)
            ok = [i for i, row in enumerate(rows) if int(row["atg_contact"])]
            if not np.array_equal(ok, d["indices"]) or len(ok) != item["accepted"]:
                raise ValueError("Bad label alignment")
            for k, i in enumerate(ok):
                tag = rows[i]["case"]
                angle = float(rows[i]["angle"])
                key = (tag, angle)
                if (
                    tag not in allowed
                    or angle not in ANGLES
                    or key in seen
                    or tag != item["admitted"][k]
                    or d["angle"][k] != angle
                    or abs(d["axis"][k].mean() - angle) > 0.1
                ):
                    raise ValueError("Out of fold, duplicated or misaligned label")
                seen.add(key)
                features = np.r_[
                    d["features"][k], d["axis"][k].mean(), d["states"][k, 0]
                ]
                records.append(
                    (g, tag, angle, features, d["states"][k], d["commands"][k])
                )
            inventory.append(item["samples"])
    return records, inventory


@torch.no_grad()
def run_fit(a, run):
    begin = perf_counter()
    torch.set_num_threads(1)
    actor, cfg, _ = load(a.base, a.archive)
    if actor.attributes is not None:
        raise ValueError("Use the registered base for each ablation")
    source = teachers(a.inputs, a.archive)
    if any(
        cfg[k] != source.info[k] for k in ("sources", "conditions", "training_sources")
    ):
        raise ValueError("Unexpected base training cases")
    samples, ids = read_batches(a.batches, cfg)
    pop = Population(a.archive, a.web, a.cache)
    sizes = [
        Shape(*map(float, tag.split("-")[1:])) for tag in source.info["conditions"]
    ]
    # Link each archived initial state to its own physical geometry. No reset solver here.
    from motionlab.infra.preparation import prepared

    shapes = list(dict.fromkeys(sizes))
    bodies = dict(zip(shapes, prepared(shapes, pop.build, 8), strict=True))
    m = [bodies[s] for s in sizes]
    c, obs, act = map(np.stack, zip(*source.demos, strict=True))
    actor.to(a.device)
    kind = actor.net.encoder.dtype

    def tensor(x):
        return torch.as_tensor(x, device=a.device, dtype=kind)

    memory = codes(actor.body, obs[0])
    groups = [cfg["training_sources"].index(name) for name in cfg["sources"]]
    features = mapping(c, obs, groups, actor, a.mode)
    actor.attributes = features.to(a.device)
    original = measurements(actor, m, obs[:, 0], c)
    actor.attributes.anchors.copy_(tensor(original[groups]))
    old = actor.features(tensor(original))
    results = []
    for n in a.angles:
        # Nested angle radii use the same database. A condition participates once.
        use = [row for row in samples if abs(row[2] - 25.0) <= n]
        if not use:
            raise ValueError("No supervision at this radius")
        g, tags, angles, raw, states, actions = zip(*use, strict=True)
        raw = tensor(np.stack(raw))
        if actor.gate.predict(raw[:, :4]).tolist() != list(g):
            raise ValueError("Learned assignment disagrees with physical source")
        if results:
            other, _, _ = load(a.base, a.archive)
            actor.net = other.net.to(a.device)
        new = actor.features(raw)
        tick = perf_counter()
        stats = extend_static(
            actor.net,
            memory,
            old,
            new,
            tensor(np.stack(states)),
            tensor(np.stack(actions)),
            rank=a.rank,
            ridge=a.ridge,
        )
        stats.update(
            seconds=perf_counter() - tick,
            original=len(old),
            added_demos=len(new),
            radius=n,
        )
        schema = dict(
            amendment=sha(a.base),
            shards=ids,
            radius=n,
            added=len(new),
            ridge=a.ridge,
            mode=a.mode,
            rank=a.rank,
            inputs="physical4, measured mean toe axis, initial state",
        )
        name = "radius" + str(n) + ".pt"
        stats["digest"] = save(
            run, name, policy_record(actor, dict(cfg, extension=schema))
        )
        stats["file"] = name
        results.append(stats)
        print(stats, flush=True)
    run.json("report.json", dict(arms=results, total_s=perf_counter() - begin))


def mapping(c, obs, groups, actor, mode):
    # Length scales for the smooth expansion are determined before scoring.
    centres = np.column_stack([c[groups], np.full(len(groups), 25.0), obs[groups, 0]])
    units = np.ones(centres.shape[1])
    units[:5] = [0.01, 0.004, 0.004, 0.004, 2.0]
    cols = actor.body.indices.cpu().numpy()
    units[5 + cols] = actor.body.scale.cpu().numpy()
    generator = torch.Generator().manual_seed(1702)
    projection = torch.randn((5, 384), dtype=torch.float64, generator=generator) * 0.6
    return InitialFeatures(
        torch.tensor(centres),
        torch.tensor(units),
        projection,
        torch.tensor(1.0 if mode == "sensors" else 0.0, dtype=torch.float64),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "inputs", "cache", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--batches", nargs="+", type=Path, required=True)
    p.add_argument("--angles", nargs="+", type=int, default=[0, 5])
    p.add_argument("--rank", type=int, default=40)
    p.add_argument("--mode", choices=["sensors", "geometry"], default="sensors")
    p.add_argument("--ridge", type=float, default=1.0e-6)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    with workdir(a.out, peak=640 * MIB) as folder:
        run_fit(a, folder)
