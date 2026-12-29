"""Re-score the original first commands on valid prefixes. No policy changes or updates."""

from collections import defaultdict
import csv
from itertools import combinations
from time import perf_counter

import numpy as np
import torch

from motionlab.data.clip_store import load_record
from motionlab.experiments.workspace import MIB, workdir
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import Sample, Targets, compare, observe
from motionlab.training.tracking_rollout import rollout
from .kinesis_probe import ARMS, SEEDS, Frozen, matrix, standing
from .probe import Meter, details
from .screen import BASE, LIBRARY, environment, load


def targets(lib, plan):
    """Use the stored 2 ms trajectory, never the 40 ms endpoint at an earlier time."""
    fields = []
    for s in lib.starts:
        a = load_record(LIBRARY, lib.rows[s.clip])
        k = np.arange(0, 21, 5)
        fields.append(
            (
                a["points_m"][k],
                a["velocity_mps"][k],
                a["com_m"][k],
                np.deg2rad(a["lumbar_rotation_vector_deg"][k]),
                np.maximum.accumulate(a["com_m"][0, 2] - a["com_m"][k, 2]),
            )
        )
    points = Sample(
        *(
            torch.as_tensor(np.stack(col, 1), dtype=plan.origin.dtype)
            for col in zip(*fields, strict=True)
        )
    )
    result = [Sample(*(v[i] for v in points)) for i in range(5)]
    for a, b in [(result[0], plan.at(0)), (result[-1], plan.at(1))]:
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-10)
    return result


def statistics(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"], r["slot"]].append(r)
    if any(len(g) != 4 for g in groups.values()):
        raise ValueError("Four paired samples required per seed and start")
    wins = ties = losses = 0
    spreads = []
    for g in groups.values():
        spreads.append(np.ptp([x["score10"] for x in g]))
        for a, b in combinations(g, 2):
            delta = (a["score10"] - b["score10"]) * (a["limit_ms"] - b["limit_ms"])
            wins += int(delta > 0)
            ties += int(delta == 0)
            losses += int(delta < 0)
    return dict(
        attempts=len(rows),
        groups=len(groups),
        valid={
            f"{k}ms": sum(x[f"score{k}"] is not None for x in rows)
            for k in (10, 20, 30, 40)
        },
        distinct10=sum(int(x > 1e-6) for x in spreads),
        within_group_range_median=np.median(spreads),
        score10_percentiles=np.percentile(
            [x["score10"] for x in rows], [0, 50, 100]
        ).tolist(),
        score10_positive=sum(x["score10"] > 0 for x in rows),
        reference_hold_branch=sum(x["hold"] for x in rows),
        better_later_limit=wins,
        same_limit_or_score=ties,
        better_earlier_limit=losses,
    )


def replay(reader, plan, weight, refs, stream, policy, arm, lib, seed, previous):
    world = reader.world
    ep = rollout(
        policy, reader, plan, weight, rng=torch.Generator().manual_seed(stream)
    )
    rows = []
    for r in details(lib, world, ep, arm, stream):
        v = previous[(seed, stream, r["slot"])]
        if not (
            float(v["first_reward"]) == r["first_reward"] == -1.0
            and int(v["first_limit_ms"]) == r["first_limit_ms"]
            and float(v["mean_command"]) == r["mean_command"]
            and float(v["first_rms"]) == r["first_rms"]
        ):
            raise RuntimeError("Original first command or outcome did not reproduce")
        rows.append(
            dict(
                arm=arm,
                seed=seed,
                stream=stream,
                slot=r["slot"],
                limit_ms=r["first_limit_ms"],
                original_reward=r["first_reward"],
            )
        )
    reader.reset(plan.initial, plan.origin, plan.feet)
    first = observe(reader.observe(first=True), plan.origin, plan.neutral, refs[0].peak)
    active = torch.ones(world.lanes, dtype=torch.bool)
    for t in range(1, 5):
        _, metrics = world.step(
            ep.batch.issued[0].to(world.dtype), active=active.numpy()
        )
        active &= ~strict_terminal(metrics)
        actual = observe(reader.observe(), plan.origin, plan.neutral, first.peak)
        match = compare(first, actual, refs[0], refs[t])
        for i, row in enumerate(rows):
            key = (seed, stream, row["slot"])
            if bool(active[i]) != (int(previous[key]["valid_ticks"]) >= t):
                raise ValueError("Prefix validity changed")
            row[f"score{t * 10}"] = float(match.reward[i]) if active[i] else None
            if t == 1:
                d = (refs[1].points[i] - refs[0].points[i]).square().sum()
                row.update(
                    hold=bool(d <= 1e-10),
                    direction=float(match.motion[i]),
                    quality=float(match.quality[i]),
                    target_mm=float(d.sqrt() * 1000),
                )
    return rows


@torch.no_grad()
def run():
    t0 = perf_counter()
    args, lib = load(SEEDS[0])
    lib = standing(lib)
    reader, weight = environment(lib, Meter)
    try:
        plan = Targets(reader.world, lib.clips, lib.starts, 4)
        refs = targets(lib, plan)
        records, originals = {k: [] for k in ARMS}, {}
        for name in ARMS:
            with (BASE / "kinesis-reset" / (name + ".csv")).open() as f:
                originals[name] = {
                    (int(r["seed"]), int(r["stream"]), int(r["slot"])): r
                    for r in csv.DictReader(f)
                }
        for seed in SEEDS:
            args.seed = seed
            actor = lib.fresh(args).eval()
            for n in range(4):
                stream = seed * 10000 + 100 + n
                for arm in ARMS:
                    adapter = Frozen(
                        actor, matrix(seed) if arm == "kinesis" else None, stream
                    )
                    records[arm].extend(
                        replay(
                            reader,
                            plan,
                            weight,
                            refs,
                            stream,
                            adapter,
                            arm,
                            lib,
                            seed,
                            originals[arm],
                        )
                    )
        result = {name: statistics(v) for name, v in records.items()}
        with workdir(BASE / "score-prefix", peak=2 * MIB) as out:
            for arm, rows in records.items():
                out.csv(arm + ".csv", rows)
            result.update(seconds=perf_counter() - t0, updates=0, decision_ms=40)
            out.json("summary.json", result)
            print(result, flush=True)
    finally:
        reader.world.close()


if __name__ == "__main__":
    run()
