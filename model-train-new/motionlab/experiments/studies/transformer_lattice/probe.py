"""Paired, frozen policy exploration. No gradients or optimization in this module.

Use the production native rollout, including its failure mask and prompts. In
this study only, the policy reuses deterministic first-step features on exact
resets and skips inference on lanes already stopped by the physical criteria.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.evaluation.phase_starts import first_limits
from motionlab.evaluation.tracking import assess
from motionlab.experiments.tracking import strict_terminal_mask
from motionlab.experiments.workspace import MIB, workdir
from motionlab.infra.native import NativeWorld
from motionlab.models.body_transformer import BodyHistory, PolicyOutput
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import PHASES, Targets
from motionlab.training.lattice import Lattice, draw, feature_rows
from motionlab.training.tracking_rollout import rollout
from .screen import BASE, describe, environment, load

JOINTS = tuple(
    f"{name}_{side}"
    for name in ("hip_flexion", "knee_angle", "ankle_angle")
    for side in "rl"
)


class Meter(NativeWorld):
    """Read-only instrumentation at 10 ms and 40 ms plus first limit event."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, trace_limits=True, **kwargs)
        self.indices = [self.m.joint(j).qposadr[0] for j in JOINTS]

    def start(self, initial):
        x = super().start(initial)
        self.ticks = 0
        self.alive = torch.ones(self.lanes, dtype=torch.bool)
        self.failure = [None] * self.lanes
        self.motion = {}
        self.initial_q = self.x[:, self.indices].copy()
        return x

    def step(self, u, *, active=None):
        x, metrics = super().step(u, active=active)
        hit = torch.as_tensor(active) & strict_terminal(metrics)
        self.alive = torch.as_tensor(active) & ~hit
        for i in torch.nonzero(hit).flatten().tolist():
            m = self.models[i]
            q = self.joint_trace[i].numpy()
            lo, hi = m.jnt_range[self.idx].T
            detail = first_limits(
                m, self.idx, np.rad2deg(np.minimum(q - lo, hi - q)), self.ticks * 10
            )
            self.failure[i] = detail
        self.ticks += 1
        if self.ticks in (1, 4):
            delta = np.rad2deg(self.x[:, self.indices] - self.initial_q)
            self.motion[self.ticks * 10] = np.where(
                self.alive.numpy()[:, None], delta, np.nan
            )
        return x, metrics


def feature_stats(rows):
    """Mean squared common direction and participation of normalized features."""
    x = rows.double()
    common = x.mean(-2).square().sum(-1)
    gram = x.transpose(-1, -2) @ x / x.shape[-2]
    n = x.shape[-2]
    return dict(
        common_fraction=common,
        mean_offdiag_cos=(n * common - 1) / (n - 1),
        participation_rank=1 / gram.square().sum((-1, -2)),
        pc1_fraction=torch.linalg.eigvalsh(gram)[..., -1],
    )


class PairedSampler:
    """Wrap the actual actor for frozen-policy probes without modifying its weights."""

    def __init__(self, policy, world):
        self.actor = policy.actor
        self.policy = policy
        self.world = world
        self.cache = None

    def reset(self, scale, share, period, stream, center=False):
        self.lattice = Lattice(share, period, center) if share else None
        self.scale = scale
        self.share = share
        self.period = period
        self.rng = torch.Generator().manual_seed(1000000 + stream)
        self.t = 0

    def _predict(self, state, ctx, memory):
        # No training step takes place between exact repeats of a reset.
        if memory is None and self.cache is not None:
            initial, condition, results = self.cache
            if not torch.equal(initial, state) or not all(
                torch.equal(x, y) for x, y in zip(condition, ctx, strict=True)
            ):
                raise ValueError("Unexpected new reset in a paired block")
            return results
        idx = self.world.alive.nonzero().flatten()
        active = (
            None
            if memory is None
            else BodyHistory(
                memory.frames[:, idx], memory.issued[idx], memory.peak[idx]
            )
        )
        values, frames, peak = self.actor._online(
            state[idx], tuple(x[idx] for x in ctx), active, self.policy.heads_with_motor
        )
        *out, motor = values

        def expand(t, axis=0):
            shape = list(t.shape)
            shape[axis] = len(state)
            return t.new_zeros(shape).index_copy_(axis, idx, t)

        preds = PolicyOutput(*(expand(v) for v in out))
        motor = expand(motor)
        results = preds, motor, expand(frames, 1), expand(peak)
        if memory is None:
            self.cache = state.clone(), tuple(v.clone() for v in ctx), results
            self.features = feature_stats(feature_rows(motor))
            self.centered = feature_stats(Lattice(0.5, center=True).rows(motor))
        return results

    def advance(self, state, ctx, memory=None, *, white=None):
        pred, motor, frames, peak = self._predict(state, ctx, memory)
        rows = self.lattice.rows(motor) if self.lattice else motor
        # A live time truncation bootstraps the original critic, not a new draw.
        if white is None:
            return pred, pred.mean, BodyHistory(frames, pred.mean, peak)
        fresh = torch.randn(
            (len(state), rows.shape[-1]), generator=self.rng, dtype=rows.dtype
        )
        if self.t % self.period == 0:
            self.latent = fresh
        self.t += 1
        pred = pred._replace(std=pred.std * self.scale)
        raw = draw(
            pred.mean, pred.std, rows, white.to(pred.mean), self.latent, self.share
        )
        return pred, raw, BodyHistory(frames, raw.clamp(0, 1), peak)


def details(lib, world, sample, arm, stream):
    b = sample.batch
    hit = strict_terminal_mask(sample)
    passed = (~strict_terminal(sample.metrics)).int().cumprod(0).sum(0)
    executed = (4 * b.duration.sum(0)).long()
    if not torch.equal(executed, passed + hit.long()):
        raise RuntimeError("Inactive suffix entered the attempt statistics")
    delta = b.issued - b.mean
    for i, s in enumerate(lib.starts):
        ticks = int(executed[i])
        fail = bool(hit[i])
        if fail != (world.failure[i] is not None):
            raise RuntimeError("Native trace and terminal mask differ")
        live = delta[b.duration[:, i] > 0, i]
        row = dict(
            arm=arm,
            stream=stream,
            slot=lib.rows[s.clip]["case"]["slot"],
            phase=PHASES[s.phase],
            index=s.step,
            ticks=ticks,
            valid_ticks=int(passed[i]),
            survived40=bool(passed[i] >= 4),
            survived80=bool(passed[i] >= 8),
            survived160=bool(passed[i] >= 16),
            failed=fail,
            first_reward=float(b.reward[0, i]),
            total_reward=float(b.reward[:, i].sum()),
            tracked=int(passed[i]) // 4,
            matches=float(sample.matches[:, i].sum()),
            first_rms=float(live[0].square().mean().sqrt()),
            mean_command=float(b.issued[0, i].mean()),
            mean_base=float(b.mean[0, i].mean()),
            max_valid_drop_mm=float(sample.metrics[: int(passed[i]), i, 2].max())
            if passed[i]
            else None,
            rms=float(live.square().mean().sqrt()),
            clipped=float((b.issued[0, i] != b.raw[0, i]).float().mean()),
            common_shift=float(live[0].mean()),
            **(world.failure[i] or {}),
        )
        for ms, values in world.motion.items():
            for j, v in zip(JOINTS, values[i], strict=True):
                row[j + f"_{ms}ms"] = None if np.isnan(v) else float(v)
        yield row


def report(rows):
    group = defaultdict(list)
    for r in rows:
        group[r["slot"], r["index"]].append(r)

    def mean(name):
        return float(np.mean([r[name] for r in rows]))

    stats = dict(
        attempts=len(rows),
        pass40=sum(r["survived40"] for r in rows),
        pass80=sum(r["survived80"] for r in rows),
        pass160=sum(r["survived160"] for r in rows),
        failed=sum(r["failed"] for r in rows),
        decisions=sum((r["ticks"] + 3) // 4 for r in rows),
        tracking_decisions=sum(r["tracked"] for r in rows),
        physical_steps=sum(r["ticks"] * 5 for r in rows),
        valid_steps=sum(r["valid_ticks"] * 5 for r in rows),
        first_rms=float(np.sqrt(np.mean([r["first_rms"] ** 2 for r in rows]))),
        clipped=mean("clipped"),
        common_shift_rms=float(
            np.sqrt(np.mean([r["common_shift"] ** 2 for r in rows]))
        ),
        first_reward=mean("first_reward"),
        sum_match_per_attempt=mean("matches"),
        mean_return=mean("total_reward"),
        changed_first_reward=sum(
            bool(np.ptp([r["first_reward"] for r in g]) > 1e-6) for g in group.values()
        ),
        starts=len(group),
        first_limits=dict(
            Counter(
                (r.get("simultaneous") or "support_or_balance")
                for r in rows
                if r["failed"]
            )
        ),
    )
    for ms in (10, 40):
        cols = [j + f"_{ms}ms" for j in JOINTS]
        vv = []
        for g in group.values():
            valid = [[r[c] for c in cols] for r in g if r[cols[0]] is not None]
            if len(valid) > 1:
                vv.append(np.var(valid, axis=0, ddof=1))
        stats[f"paired_starts_{ms}ms"] = len(vv)
        if vv:
            spread = np.sqrt(np.mean(vv, 0).reshape(3, 2).mean(1))
            for key, value in zip(("hip", "knee", "ankle"), spread, strict=True):
                stats[f"{key}_sd_{ms}ms_deg"] = float(value)
    return stats


@torch.no_grad()
def probe(out, seed, repetitions, sigma, share, horizon):
    start = perf_counter()
    args, lib = load(seed)
    original = args.sigma
    arms = {
        "A": (original, 0.0, 1, False),
        "B": (sigma, 0.0, 1, False),
        "C": (sigma, share, 1, False),
        "D": (sigma, share, 4, False),
        "E": (sigma, share, 1, True),
        "F": (sigma, share, 4, True),
    }
    out.json(
        "config.json",
        dict(
            describe(lib, seed),
            base_sigma=original,
            repetitions=repetitions,
            arms=arms,
            horizon=horizon,
        ),
    )
    out.csv("qualification.csv", lib.log)
    actor = lib.fresh(args).eval()
    native = [
        assess(actor.actor, m, r) for m, r in zip(lib.models, lib.clips, strict=True)
    ]
    out.csv("evaluation.csv", native)
    print(
        "deterministic",
        len(native),
        "first failures",
        Counter(r["simultaneous"] for r in native),
        flush=True,
    )
    reader, weight = environment(lib, Meter)
    world = reader.world
    try:
        plan = Targets(world, lib.clips, lib.starts, horizon)
        sampler = PairedSampler(actor, world)
        summary = dict(setup_s=perf_counter() - start, groups={})
        previous = None
        for label, (std, fraction, period, center) in arms.items():
            timer = perf_counter()
            records = []
            for i in range(repetitions):
                stream = seed * 10000 + 100 + i
                sampler.reset(std / original, fraction, period, stream, center)
                sample = rollout(
                    sampler,
                    reader,
                    plan,
                    weight,
                    rng=torch.Generator().manual_seed(stream),
                )
                records.extend(details(lib, world, sample, label, stream))
            if label == "A":
                stats = {k: float(v.mean()) for k, v in sampler.features.items()}
                summary["features"] = stats
                summary["centered"] = {
                    k: float(v.mean()) for k, v in sampler.centered.items()
                }
                print("features", stats, summary["centered"], flush=True)
            if label in ("C", "E"):
                previous = records
            if label in ("D", "F"):
                for a, b in zip(previous, records, strict=True):
                    for k in (
                        "slot",
                        "index",
                        "stream",
                        "survived40",
                        "first_reward",
                        "first_rms",
                        "clipped",
                    ):
                        if a[k] != b[k]:
                            raise ValueError(
                                f"Unpaired initial draw for paired periods in {k}"
                            )
            out.csv(f"attempts-{label}.csv", records)
            group = {
                name: report([r for r in records if name in ("all", r["phase"])])
                for name in ("all", *PHASES)
                if any(name in ("all", r["phase"]) for r in records)
            }
            group["seconds"] = perf_counter() - timer
            summary["groups"][label] = group
            print(
                json.dumps([label, group["seconds"], group["all"], group["standing"]]),
                flush=True,
            )
        summary["wall_s"] = perf_counter() - start
        summary["native_steps"] = sum(r["ticks"] * 5 for r in native)
        summary["native_pass40"] = sum(r["valid_ticks"] >= 4 for r in native)
        summary["native_atg"] = sum(r["historic_atg"] for r in native)
        out.json("summary.json", summary)
    finally:
        world.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="comparison-7")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--share", type=float, default=0.5)
    opts = parser.parse_args()
    if (
        Path(opts.output).name != opts.output
        or opts.repetitions < 2
        or not 0 < opts.sigma < 1
        or not 0 < opts.share < 1
        or opts.horizon < 4
    ):
        parser.error(
            "Require a new directory, at least two draws, nondegenerate std/share and at least 4 decisions"
        )
    with workdir(BASE / opts.output, peak=16 * MIB) as run:
        probe(run, opts.seed, opts.repetitions, opts.sigma, opts.share, opts.horizon)
