"""Paired exploration on the 18 training starts. Frozen Transformer, no PPO.

The external matrix models only the initial covariance of the KINESIS head.
It never produces a mean, acts as a controller, or becomes an actor weight.
"""

from argparse import ArgumentParser
from collections import Counter
from copy import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.experiments.workspace import MIB, workdir
from motionlab.tasks.tracking import Targets
from motionlab.training.tracking_rollout import rollout
from .probe import Meter, details
from .screen import BASE, describe, environment, load

SEEDS = (7, 19, 31)
ARMS = ("independent", "kinesis")


def standing(library):
    lib = copy(library)
    lib.starts = [s for s in library.starts if s.phase == 0]
    if not (
        len(lib.starts) == len(lib.rows) == 18
        and {s.clip for s in lib.starts} == set(range(18))
        and all(s.step == 0 for s in lib.starts)
        and all(r["case"]["split"] == "train" for r in lib.rows)
    ):
        raise ValueError("Expected all 18 qualified training stands at frame zero")
    return lib


def matrix(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return torch.nn.Linear(512, 354).weight.detach() * 0.1


def direct(mean, white, latent=None, w=None):
    """Return raw samples in MotionLab units. The actuator box follows later."""
    if (latent is None) != (w is None):
        raise ValueError("Expected both latent vector and projection")
    raw = 2 * mean - 1 + white
    if w is not None:
        raw = raw + latent @ w.T
    return (raw + 1) * 0.5


class Frozen:
    """Adapter for native rollout. State and action history remain causal."""

    def __init__(self, policy, w, stream):
        self.policy = policy
        self.actor = policy.actor
        self.w = w
        self.generator = torch.Generator().manual_seed(stream + 1000000)

    def advance(self, state, ctx, memory=None, *, white=None):
        out, _, history = self.policy.advance(state, ctx, memory)
        if white is None:
            return out, out.mean, history  # bootstrap prediction
        z = None
        variance = torch.ones_like(out.mean)
        if self.w is not None:
            z = torch.randn(
                (len(state), self.w.shape[1]),
                generator=self.generator,
                dtype=out.mean.dtype,
            )
            variance += self.w.square().sum(-1)
        raw = direct(out.mean, white.to(out.mean), z, self.w)
        # Marginal scales only. These batches are never used to estimate PPO ratios.
        return (
            out._replace(std=variance.sqrt() / 2),
            raw,
            history._replace(issued=raw.clamp(0, 1)),
        )


def stats(records):
    limit = [r["first_limit_ms"] for r in records if r.get("first_limit_ms")]
    ticks = np.array([r["ticks"] for r in records])
    return dict(
        n=len(records),
        **{
            f"pass{ms}": sum(r[f"survived{ms}"] for r in records)
            for ms in (40, 80, 160)
        },
        counted_steps=int(ticks.sum() * 5),
        rms=float(np.sqrt(np.mean([r["first_rms"] ** 2 for r in records]))),
        clipped=float(np.mean([r["clipped"] for r in records])),
        reward_mean=float(np.mean([r["first_reward"] for r in records])),
        reward_range=np.ptp([r["first_reward"] for r in records]).item(),
        first_limit_ms=np.percentile(limit, [0, 50, 100]).tolist() if limit else [],
        failed_tick_ms=sorted({10 * r["ticks"] for r in records if r["failed"]}),
        cause=Counter(
            r.get("simultaneous") or "support_or_balance"
            for r in records
            if r["failed"]
        ),
    )


def paired(a, b):
    keys = ("seed", "stream", "slot", "phase", "index", "mean_base")
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in keys):
            raise AssertionError("Different reset, stream or first command mean")
    return {
        key: sum(x[key] != y[key] for x, y in zip(a, b, strict=True))
        for key in (
            "first_reward",
            "first_limit_ms",
            "ticks",
            "survived40",
            "survived80",
            "survived160",
        )
    }


@torch.no_grad()
def run(folder):
    start = perf_counter()
    with workdir(folder, peak=12 * MIB) as out:
        args, original = load(SEEDS[0])
        lib = standing(original)
        out.json(
            "config.json",
            dict(
                describe(original, SEEDS[0]),
                network_seeds=SEEDS,
                control="raw signed Gaussian to [0,1], original Transformer mean",
                projection="separate Linear(512,354).weight * 0.1 per seed",
                action_log_std=0,
                latent_log_std=0,
                period=1,
                horizon=4,
                repetitions=4,
                stage="standing",
                starts=len(lib.starts),
            ),
        )
        out.csv("qualification.csv", original.log)
        reader, weight = environment(lib, Meter)
        all_rows = {arm: [] for arm in ARMS}
        summary = {"setup_s": perf_counter() - start, "seeds": {}}
        try:
            plan = Targets(reader.world, lib.clips, lib.starts, 4)
            for seed in SEEDS:
                t = perf_counter()
                args.seed = seed
                policy = lib.fresh(args).eval()
                w = matrix(seed)
                by_arm = {arm: [] for arm in ARMS}
                for i in range(4):
                    stream = seed * 10000 + 100 + i
                    for arm in ARMS:
                        model = Frozen(policy, w if arm == "kinesis" else None, stream)
                        ep = rollout(
                            model,
                            reader,
                            plan,
                            weight,
                            rng=torch.Generator().manual_seed(stream),
                        )
                        entries = [
                            dict(seed=seed, **r)
                            for r in details(lib, reader.world, ep, arm, stream)
                        ]
                        by_arm[arm].extend(entries)
                        all_rows[arm].extend(entries)
                result = {arm: stats(by_arm[arm]) for arm in ARMS}
                result["paired_changes"] = paired(*(by_arm[p] for p in ARMS))
                result["seconds"] = perf_counter() - t
                summary["seeds"][str(seed)] = result
                print(seed, json.dumps(result), flush=True)
            for arm, records in all_rows.items():
                out.csv(arm + ".csv", records)
                summary[arm] = stats(records)
            summary["paired_changes"] = paired(*(all_rows[p] for p in ARMS))
            summary["seconds"] = perf_counter() - start
            out.json("summary.json", summary)
            print(
                json.dumps({k: v for k, v in summary.items() if k != "seeds"}),
                flush=True,
            )
        finally:
            reader.world.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="kinesis-reset")
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output:
        parser.error("Expected an output directory name")
    run(BASE / args.output)
