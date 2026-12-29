"""Matched cumulative feedback fits from measured student transitions."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from motionlab.data.artifacts import sha
from motionlab.data.feedback import local_policy
from motionlab.data.transition_visits import merge_transitions
from motionlab.experiments.workspace import workdir, MIB
from motionlab.training.conditional_bc import assign_response
from .aggregate import codes
from .cohort import correction_roster
from .evaluation import load
from .fresh import archive_gains, ANCHORS, policy_record, save
from .turnout import ANGLES


def measured(folder, digest, cfg):
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        sha(folder / "paired.npz") != meta["samples"]
        or meta["behavior"] != digest
        or meta["banks"] != cfg["banks"]
        or set(meta["tags"]) - set(sum(correction_roster().values(), []))
        or set(meta["angle"]) - set(ANGLES)
        or meta["period"] != cfg["period"]
        or meta["command_interval"] != cfg["block"]
    ):
        raise ValueError("Unbound transition data or train split changed")
    with np.load(folder / "paired.npz", allow_pickle=False) as f:
        d = dict(f)
    labels = np.asarray(meta["groups"])
    indices = d["subject"]
    if (
        len(labels) != len(meta["tags"])
        or not np.array_equal(
            indices, np.tile(np.arange(len(labels)), meta["replicas"])
        )
        or np.any(d["valid"] & (d["fresh"] | d["invalid"]))
        or int(d["valid"].sum()) != meta["new_transitions"]
    ):
        raise ValueError("Invalid paired indexing")
    return meta, d, labels[indices]


def joint_data(first, extras):
    """Append whole replica sequences once, never individual time rows."""
    items = [first, *extras]
    data = {key: [] for key in ("X", "Y", "valid")}
    groups = []
    seen = set()
    shards = []
    for meta, batch, g in items:
        width = len(meta["tags"])
        accepted = []
        if len(set(zip(meta["tags"], meta["angle"], strict=True))) != width:
            raise ValueError("Repeated condition inside a shard")
        for i, subject in enumerate(batch["subject"]):
            key = (
                meta["tags"][subject],
                meta["angle"][subject],
                meta["seed"],
                float(batch["sigma"][i]),
            )
            if key not in seen:
                seen.add(key)
                accepted.append(i)
        if not accepted or (not shards and len(accepted) != len(g)):
            raise ValueError("Repeated shard or invalid base order")
        for key in data:
            data[key].append(batch[key][:, accepted])
        groups.append(g[accepted])
        shards.append(
            dict(
                sha=meta["samples"],
                rows=len(accepted),
                lanes=len(g),
                valid=int(batch["valid"][:, accepted].sum()),
            )
        )
    return (
        {k: np.concatenate(v, axis=1) for k, v in data.items()},
        np.concatenate(groups),
        shards,
    )


@torch.no_grad()
def main(a, run):
    torch.set_num_threads(1)
    start = time.perf_counter()
    actor, meta, _ = load(a.base, a.archive)
    digest = sha(a.base)
    first = measured(a.visits, digest, meta)
    record = first[0]
    d, group, shards = joint_data(first, [measured(v, digest, meta) for v in a.extra])
    if a.extra and a.sizes != [record["replicas"]]:
        raise ValueError("Use all replicas when joining extra shards")
    if sha(a.inputs / "return-a" / "movement.npz") != meta["inputs"]["data"]:
        raise ValueError("Source changed")
    with np.load(a.inputs / "return-a" / "movement.npz", allow_pickle=False) as ref:
        h = codes(actor.body, ref["states"][: -1 : meta["block"]])
    bases = []
    for (bank, _), key in zip(ANCHORS, meta["banks"], strict=True):
        path = a.inputs / bank / "impulses.npz"
        if sha(path) != key:
            raise ValueError("Mismatched source")
        with np.load(path, allow_pickle=False) as f:
            bases.append(f["Z"])
    names = [n for n, _ in ANCHORS]
    results = []
    for size in a.sizes:
        if size > record["replicas"] or size < 1:
            raise ValueError("No such prefix")
        # Stratify each prefix across noise amplitude; keep each lane and all
        # of its successive observations together. Prefixes are independent of outcomes.
        total = record["replicas"]
        order = [0, total - 1] if total >= 2 else [0]
        while len(order) < total:
            order.append(
                max(
                    (i for i in range(total) if i not in order),
                    key=lambda i: min(abs(i - j) for j in order),
                )
            )
        rows = np.isin(np.arange(len(group)) // len(record["tags"]), order[:size])
        if a.extra:
            rows[:] = True
        tick = time.perf_counter()

        def solve(bank, train, count):
            slot = names.index(bank)
            keep = rows & (group == slot)
            valid = d["valid"][:, keep]
            joined = merge_transitions(train, d["X"][:, keep], d["Y"][:, keep], valid)
            settings = meta["identification"][slot]
            if settings["bank"] != bank:
                raise ValueError("Unrelated ridge fit")
            ridge = np.asarray(settings["regression"]["ridge"])[:, None, None]
            gain = local_policy(joined, ridge=ridge)
            return gain, dict(
                held_ridge=True,
                measurements=int(valid.sum()),
                existing_lanes=train["X"].shape[1],
            )

        gains, report = archive_gains(a.inputs, meta, workers=3, supplemental=solve)
        assign_response(actor.net, h, bases, gains)
        cfg = dict(
            meta,
            paired=dict(
                behavior=digest,
                transitions=record["samples"],
                replicas=size,
                selection=order[:size],
                sources=shards,
                details=report,
            ),
        )
        key = save(run, f"visits-{size}.pt", policy_record(actor, cfg))
        item = dict(
            checkpoint=key,
            seconds=time.perf_counter() - tick,
            replicas=size,
            measurements=int(d["valid"][:, rows].sum()),
            detail=report,
            sources=shards,
        )
        print(size, item["measurements"], item["seconds"], key, flush=True)
        results.append(item)
    run.json("fits.json", dict(records=results, total_s=time.perf_counter() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "inputs", "base", "visits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 6])
    p.add_argument("--extra", type=Path, nargs="+", default=[])
    a = p.parse_args()
    with workdir(a.out, peak=320 * MIB) as run:
        main(a, run)
