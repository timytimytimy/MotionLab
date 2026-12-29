"""Additional paired initial-noise probes on non-standing training starts only."""

from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.experiments.workspace import MIB, workdir
from motionlab.models.body_transformer import BodyHistory
from motionlab.tasks.tracking import PHASES, Targets, observe, compare
from motionlab.training.tracking_rollout import rollout
from .kinesis_probe import ARMS, SEEDS, Frozen, matrix, stats, standing
from .probe import Meter, PairedSampler, details
from .screen import BASE, describe, environment, load


class Compact(PairedSampler):
    """Reuse identical first inputs across repeats, skip stopped lanes only."""

    def advance(self, state, ctx, memory=None):
        pred, _, frames, peak = self._predict(state, ctx, memory)
        return pred, pred.mean, BodyHistory(frames, pred.mean, peak)


class Tape:
    """Read exactly the landmarks the task saw. No extra physics or scores."""

    def __init__(self, reader):
        self.reader = reader
        self.world = reader.world

    def reset(self, *a):
        self.entries = []
        return self.reader.reset(*a)

    def observe(self, **kw):
        x = self.reader.observe(**kw)
        self.entries.append(x)
        return x

    def metrics(self, plan, ep):
        peak = plan.at(0).peak
        prev = None
        for t, entry in enumerate(self.entries):
            x = observe(entry, plan.origin, plan.neutral, peak)
            peak = x.peak
            if t:
                target = plan.at(t)
                diff = (
                    torch.linalg.vector_norm(x.points - target.points, dim=-1).mean(-1)
                    * 1000
                )
                quality, motion, _ = compare(prev, x, plan.at(t - 1), target)
                valid = (ep.batch.duration[t - 1] > 0) & (~ep.batch.terminal[t - 1])
                if (plan.remaining <= t).any():
                    raise ValueError("Unexpected end of reference")
                for i in torch.where(valid)[0].tolist():
                    score = ep.matches[t - 1, i].item()
                    yield (
                        i,
                        dict(
                            decision=t,
                            err_mm=diff[i].item(),
                            quality=quality[i].item(),
                            direction=motion[i].item(),
                            score=score,
                        ),
                    )
            prev = x


def changes(v):
    d = np.asarray(v)
    return dict(
        n=len(d),
        up=int((d > 1e-6).sum()),
        down=int((d < -1e-6).sum()),
        mean=float(d.mean()) if len(d) else None,
    )


def aggregate(rows, moves):
    groups = {}
    for phase in (*PHASES[1:], "all"):

        def keep(r):
            return phase == "all" or r["phase"] == phase

        a, b = ([r for r in rows if r["arm"] == arm and keep(r)] for arm in ARMS)
        name = ("seed", "slot", "phase", "stream", "index")

        def key(row):
            return tuple(row[k] for k in name)

        if any(
            key(x) != key(y) or x["mean_base"] != y["mean_base"]
            for x, y in zip(a, b, strict=True)
        ):
            raise RuntimeError("Unpaired starting conditions")
        by_arm = {}
        packed = []
        for arm, j in zip(ARMS, (a, b), strict=True):
            ticks = [r for r in moves if r["arm"] == arm and keep(r)]
            g = stats(j)
            g["tracked"] = sum(x["tracked"] for x in j)
            g["sum_score"] = sum(x["matches"] for x in j)
            g["mean_return"] = float(np.mean([x["total_reward"] for x in j]))
            if len(ticks) != g["tracked"]:
                raise RuntimeError(
                    "Mismatch between complete decisions and physical mask"
                )
            g["err_mm"] = (
                float(np.mean([x["err_mm"] for x in ticks])) if ticks else None
            )
            by_arm[arm] = g
            packed.append({(*key(x), x["decision"]): x for x in ticks})
        da, db = packed
        common = sorted(da.keys() & db.keys())
        paired = {
            k: changes([y[k] - x[k] for x, y in zip(a, b, strict=True)])
            for k in (
                "first_reward",
                "total_reward",
                "matches",
                "tracked",
                "survived40",
                "survived80",
                "survived160",
            )
        }
        for k in ("err_mm", "score", "direction"):
            paired["common_" + k] = changes([db[key][k] - da[key][k] for key in common])
        groups[phase] = dict(**by_arm, paired=paired)
    return groups


@torch.no_grad()
def run(folder):
    start = perf_counter()
    with workdir(folder, peak=24 * MIB) as out:
        args, original = load(SEEDS[0])
        standing(original)  # verify the same 18 training clips
        lib = copy(original)
        lib.starts = [s for s in original.starts if s.phase > 0]
        if len(lib.starts) != 71:
            raise ValueError("Expected 71 non-standing qualified starts")
        out.json(
            "config.json",
            dict(
                describe(original, SEEDS[0]),
                network_seeds=SEEDS,
                stage="nonstanding",
                starts=len(lib.starts),
                horizon=4,
                repetitions=4,
                period=1,
                action_log_std=0,
                latent_log_std=0,
            ),
        )
        out.csv("qualification.csv", original.log)
        reader, weight = environment(lib, Meter)
        tape = Tape(reader)
        timings = {}
        rows, moves = [], []
        try:
            plan = Targets(reader.world, lib.clips, lib.starts, 4)
            setup = perf_counter() - start
            for seed in SEEDS:
                now = perf_counter()
                args.seed = seed
                policy = Compact(lib.fresh(args).eval(), reader.world)
                w = matrix(seed)
                for i in range(4):
                    stream = seed * 10000 + 100 + i
                    for arm in ARMS:
                        model = Frozen(policy, w if arm == "kinesis" else None, stream)
                        ep = rollout(
                            model,
                            tape,
                            plan,
                            weight,
                            rng=torch.Generator().manual_seed(stream),
                        )
                        batch = [
                            dict(seed=seed, **r)
                            for r in details(lib, reader.world, ep, arm, stream)
                        ]
                        rows.extend(batch)
                        for lane, x in tape.metrics(plan, ep):
                            meta = {
                                k: batch[lane][k]
                                for k in (
                                    "arm",
                                    "seed",
                                    "slot",
                                    "phase",
                                    "stream",
                                    "index",
                                )
                            }
                            moves.append(dict(**meta, **x))
                    g = aggregate(rows, moves)["all"]
                    print(
                        seed,
                        i,
                        [
                            (
                                arm,
                                g[arm]["n"],
                                g[arm]["pass40"],
                                g[arm]["pass80"],
                                g[arm]["pass160"],
                                round(g[arm]["sum_score"], 4),
                            )
                            for arm in ARMS
                        ],
                        g["paired"]["common_err_mm"],
                        flush=True,
                    )
                timings[str(seed)] = perf_counter() - now
                out.json(
                    f"seed-{seed}.json",
                    aggregate(
                        [r for r in rows if r["seed"] == seed],
                        [r for r in moves if r["seed"] == seed],
                    ),
                )
            out.csv("attempts.csv", rows)
            out.csv("moves.csv", moves)
            out.json(
                "summary.json",
                dict(
                    groups=aggregate(rows, moves),
                    seed_s=timings,
                    setup_s=setup,
                    seconds=perf_counter() - start,
                ),
            )
            print("seconds", perf_counter() - start, flush=True)
        finally:
            reader.world.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="kinesis-phases")
    opt = parser.parse_args()
    if Path(opt.output).name != opt.output or not opt.output:
        parser.error("Expected an output directory name")
    run(BASE / opt.output)
