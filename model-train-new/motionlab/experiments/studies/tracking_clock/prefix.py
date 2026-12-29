"""Frozen starts. Check whether scoring later valid intervals rewards later failure.

No training, checkpoint, auxiliary label or change to an episode. Use exactly
the same first raw action for the coarse score and the early-feedback score.
"""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.experiments.tracking import Library, tracking_clock
from motionlab.experiments.workspace import workdir
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest
from motionlab.tasks.squat import substep_clearance
from motionlab.tasks.tracking import Targets, compare, observe
from motionlab.training.lattice import Lattice
from motionlab.training.tracking_rollout import rollout

from .compare import CATALOGUE, DONOR, LIBRARY, RECIPE, SEEDS, describe, options


class Trace(Landmarks):
    def observe(self, *, first=False):
        observation = super().observe(first=first)
        if first:
            self.states, self.margins = [], []
        else:
            self.margins.append(substep_clearance(self.world).clone())
        self.states.append(observation)
        return observation


def pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["draw"] >= 0:
            groups[r["seed"], r["slot"]].append(r)
    summary = defaultdict(int)
    summary["groups"] = len(groups)
    for group in groups.values():
        if len(group) != 4 or {r["draw"] for r in group} != set(range(4)):
            raise ValueError("Unpaired draws")
        for key in ("score_10", "reward"):
            summary[key + "_distinct"] += int(len({r[key] for r in group}) == 4)
        for a, b in combinations(group, 2):
            dt = a["first_limit_ms"] - b["first_limit_ms"]
            if dt == 0:
                summary["time_tied"] += 1
                continue
            summary["different_time"] += 1
            summary["cross_tick"] += int(a["valid"] != b["valid"])
            for key in ("score_10", "reward"):
                sign = (a[key] - b[key]) * dt
                result = "later" if sign > 0 else "earlier" if sign < 0 else "tie"
                summary[key + "_" + result] += 1
                if a["valid"] != b["valid"]:
                    summary[key + "_cross_" + result] += 1
    return dict(summary)


@torch.no_grad()
def measure(world, lib):
    reader = Trace(world, TRACK, ("sacrum", "lumbar1"))
    starts = [s for s in lib.starts if s.phase == 0]
    weights = torch.tensor(
        [-m.opt.gravity[2] * m.body_subtreemass[1] for m in lib.models]
    )
    rows = []
    for seed in SEEDS:
        standard = None
        for arm in ("B", "C", "D"):
            args = options(
                SimpleNamespace(
                    seed=seed, arm=arm, out=Path("unused"), updates=4, epochs=2
                )
            )
            ac = lib.fresh(args).eval()
            clock = tracking_clock(args)
            plan = Targets(world, lib.clips, starts, clock.stride, clock=clock)
            for draw in range(-1, 4) if arm == "B" else (-1,):
                key = seed * 10_000 + draw + 100
                sample = rollout(
                    ac,
                    reader,
                    plan,
                    weights,
                    rng=None if draw < 0 else torch.Generator().manual_seed(key),
                    latent_rng=torch.Generator().manual_seed(key + 1),
                    lattice=Lattice(0.5, clock.stride),
                )
                b = sample.batch
                if draw < 0:
                    if standard is None:
                        standard = b.issued[0].clone()
                    torch.testing.assert_close(b.issued[0], standard, rtol=0, atol=0)
                before = observe(
                    reader.states[0], plan.origin, plan.neutral, plan.at(0).peak
                )
                first = observe(
                    reader.states[1], plan.origin, plan.neutral, before.peak
                )
                metric = compare(before, first, plan.at(0), plan.at(0, 1))
                all_q = torch.cat(reader.margins, dim=1)
                for i in range(world.lanes):
                    ticks = int(4 * b.duration[:, i].sum())
                    limit = torch.nonzero(all_q[i, : ticks * 5] < 0).flatten()
                    if not len(limit) or int(limit[0]) < 5:
                        raise ValueError(
                            "Prefix test needs a valid 10 ms and a measured limit"
                        )
                    n = int((b.duration[:, i] > 0).sum())
                    delta = (
                        None
                        if n < 2
                        else float(
                            (b.issued[1, i] - b.issued[0, i]).square().mean().sqrt()
                        )
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "slot": i,
                            "draw": draw,
                            "ticks": ticks,
                            "valid": ticks - 1,
                            "first_limit_ms": 2 * (1 + int(limit[0])),
                            "score_10": float(metric.reward[i]),
                            "reward": float(b.reward[:, i].sum()),
                            "decisions": n,
                            "change_rms": delta,
                            "clearance10_deg": float(reader.margins[0][i, -1]),
                            "limit_peak_deg": float(-all_q[i, : ticks * 5].min()),
                        }
                    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    if (
        digest(LIBRARY / "catalogue.json") != CATALOGUE
        or digest(LIBRARY / "recipe.json") != RECIPE
    ):
        p.error("Expected the approved pilot library")
    torch.set_num_threads(1)
    timer = perf_counter()
    args = options(SimpleNamespace(seed=7, arm="B", out=opts.out, updates=4, epochs=2))
    with workdir(opts.out) as log:
        lib = Library(LIBRARY, DONOR, args)
        describe(lib, 7)
        ids = [lib.unique.index(m) for m in lib.models]
        world = NativeWorld(
            lib.unique[0], len(ids), 1, subjects=(lib.unique, ids), trace_limits=True
        )
        try:
            rows = measure(world, lib)
        finally:
            world.close()
        report = dict(
            seconds=perf_counter() - timer,
            attempts=len(rows),
            steps=sum(r["ticks"] for r in rows) * 5,
            **pairs(rows),
        )
        log.csv("prefix.csv", rows)
        log.json("results.json", report)
        print(report)


if __name__ == "__main__":
    main()
