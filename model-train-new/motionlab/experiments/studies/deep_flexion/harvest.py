"""Collect local muscle improvements at states actually visited by a fixed actor.

Return compact, accepted rows only. Body IDs are local to a registered split.
The main trajectory never receives the optimized or corrected future actions.
"""

import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.candidates import CandidateBatch
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from .branch_grid import bank, solve
from .cohort import groups, correction_roster
from .evaluation import load
from .lesson import Batched
from .population import Population

SOURCES = ("probes", "probes-425", "probes-475")


def setup(pop, center, source, angles, count, group="rollin"):
    roster = correction_roster(center)
    if group not in roster or not 0 < count <= len(roster[group]) // 3:
        raise ValueError("Unknown training group or count")
    side = [center - 25, center, center + 25].index(source)
    groups0 = groups(group, center)[:count]
    batches = [pop.setup(groups0, pitch=p) for p in angles]
    m0, _, tags, _ = batches[0]
    if any(b[2] != tags for b in batches) or not set(tags) <= set(roster[group]):
        raise ValueError("Unexpected body")
    ids = np.arange(side, len(m0), 3)
    m = [m0[i] for i in ids] * len(angles)
    x = np.concatenate([b[1][ids] for b in batches])
    c = np.concatenate([b[3][ids] for b in batches])
    return m, x, [tags[i] for i in ids], c


@torch.no_grad()
def harvest(actor, cfg, pop, probes, a, run, style):
    started = time.perf_counter()
    spec, ref = bank(probes, cfg)
    width = spec["cfg"]["width"]
    if cfg["sources"][style] != spec["teacher"]:
        raise ValueError("Incorrect teacher ordering")
    m, x, tags, c = setup(pop, cfg["condition"]["width"], width, a.angles, a.subjects)
    if set(tags) & set(cfg["conditions"]):
        raise ValueError("Must use only new training bodies")
    g = actor.gate.predict(torch.as_tensor(c, device=a.device))
    if not (g == style).all():
        raise ValueError("Body selected a different learned basis")
    from .technique import measurements

    infer = Conditional(actor, measurements(actor, m, x, c), project=StaticProduct)
    world = Batched(m, x, ref, a.threads, 4, cfg["goal"])
    task = world.task
    batch = CandidateBatch(
        m, x, task.out.qi, task.out.vi, a.candidates, a.device, concurrent=a.overlap
    )
    records = []
    packed = []
    seconds = time.perf_counter() - started
    print(
        "style", style, width, "setup", round(seconds, 3), "starts", len(x), flush=True
    )
    t = time.perf_counter()
    try:
        for i in range(len(ref["ticks"])):
            if not world.valid.any():
                break
            sensors, mode, accepted, raw, axes, row = solve(
                world, batch, infer, i, a.candidates
            )
            if accepted.any():
                lanes = np.flatnonzero(accepted)
                target = np.clip(
                    raw[lanes] + np.einsum("ijk,ik->ij", axes[lanes], mode[lanes]),
                    0.0,
                    1.0,
                )
                packed.append(
                    (
                        np.full(len(lanes), i, np.int32),
                        lanes.astype(np.int32),
                        sensors[lanes],
                        mode[lanes],
                        target,
                    )
                )
            # Actual on-policy transition, including failures. No teacher action
            # is sent back to the student or used to synthesize its next input.
            world.advance(raw.clip(0.0, 1.0), i)
            records.append(row)
            if not i % 25:
                print(
                    "i",
                    i,
                    "active",
                    row["active"],
                    "verified",
                    row["valid_labels"],
                    "s",
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
    finally:
        batch.close()
        world.close()
    name = "style-" + str(style)
    run.csv(name + ".csv", records)
    if packed:
        columns = [np.concatenate(field) for field in zip(*packed, strict=True)]
    else:
        dims = (infer.net.body.response.shape[1] // task.size, task.size, m[0].nu)
        columns = [np.empty(0, dtype=np.int32) for _ in range(2)] + [
            np.empty((0, d)) for d in dims
        ]
    data = run.arrays(
        name + ".npz",
        **dict(
            zip(
                ("decision", "lane", "sensor", "delta", "excitation"),
                columns,
                strict=True,
            )
        ),
    )
    info = dict(
        file=name + ".npz",
        sha=data,
        style=style,
        width=width,
        subjects=tags,
        angles=a.angles,
        starts=hashlib.sha256(x).hexdigest(),
        probe=spec["sha"],
        setup_s=seconds,
        active_ticks=int(world.prefix.sum()),
        seconds=time.perf_counter() - t,
    )
    info.update({k: sum(r[k] for r in records) for k in records[0] if k != "i"})
    print(
        name,
        {
            k: v
            for k, v in info.items()
            if k in ("active", "candidates", "seconds", "valid_labels", "rescued")
        },
        flush=True,
    )
    return info


def main(a, run):
    from motionlab.infra.warp import warp_scope

    if len(set(a.angles)) != len(a.angles) or not all(15 <= p <= 35 for p in a.angles):
        raise ValueError("Invalid or duplicate foot settings")
    torch.set_num_threads(1)
    t = time.perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    pop = Population(a.archive, a.web, a.cache, workers=a.workers)
    info = dict(
        behavior=sha(a.weights),
        angles=a.angles,
        subjects=a.subjects,
        candidates=a.candidates,
        basis=cfg["sources"],
        files=[],
        teacher_forcing=False,
    )
    with warp_scope(a.device):
        actor.to(a.device)
        for style, folder in enumerate(SOURCES):
            run.disk.check(256 * MIB)
            result = harvest(actor, cfg, pop, a.inputs / folder, a, run, style)
            info["files"].append(result)
            info.update(
                elapsed_s=time.perf_counter() - t,
                complete=len(info["files"]) == len(SOURCES),
            )
            run.json("manifest.json", info, replace=True)
    print("complete", round(info["elapsed_s"], 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "weights", "inputs", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=20)
    p.add_argument("--angles", type=float, nargs="+", default=[25.0])
    p.add_argument("--subjects", type=int, choices=range(1, 25), default=24)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=True)
    a = p.parse_args()
    with workdir(a.out, peak=256 * MIB) as run:
        main(a, run)
