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
from .cohort import protocol
from .evaluation import load
from .fresh import archive_gains, ANCHORS, policy_record, save
from .turnout import ANGLES


def measured(folder, digest, cfg):
    meta = json.loads((folder / "manifest.json").read_text())
    if (
        sha(folder / "paired.npz") != meta["samples"]
        or meta["behavior"] != digest
        or meta["banks"] != cfg["banks"]
        or set(meta["tags"]) - set(protocol()["rollin"])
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


@torch.no_grad()
def main(a, run):
    torch.set_num_threads(1)
    start = time.perf_counter()
    actor, meta, _ = load(a.base, a.archive)
    digest = sha(a.base)
    record, d, group = measured(a.visits, digest, meta)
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
        )
        print(size, item["measurements"], item["seconds"], key, flush=True)
        results.append(item)
    run.json("fits.json", dict(records=results, total_s=time.perf_counter() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "inputs", "base", "visits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=[2, 6])
    a = p.parse_args()
    with workdir(a.out, peak=320 * MIB) as run:
        main(a, run)
