"""Three independently ablatable training losses for recurrent muscle PPO.

Only training receives a trajectory score. The saved actor and safety gates
are the same as for the plain 354-channel policy.
"""

import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from family_cohort import labels, training
from family_scale import geometric_exclusions, run, sha, worlds
from family_study import load_policy
from motor_ppo import MusclePolicy, advantages

ARMS = {
    "legacy": (False, False, False),
    "full": (True, True, True),
    "raw": (False, True, True),
    "terminal": (True, False, True),
    "free": (True, True, False),
}


def terminal(hit, depth, valid, period, goal, height, speed, knee):
    """One complete rep earns one point. All auxiliary terms sum to <=0.2."""
    progress = (depth / goal).clamp(0, 1)
    precision = torch.exp(-(depth - goal - 2.5).abs() / 10.0)
    recovery = torch.exp(-(height / 10.0 + speed / 60.0 + knee / 5.0) / 3.0)
    # Never read tail quality from an invalid suffix, even if it looks stable.
    tail = torch.where(valid == period, recovery, 0.0)
    return (
        hit.float()
        + 0.05 * progress
        + 0.03 * precision
        + 0.06 * valid / period
        + 0.06 * progress * tail
    )


def temporal_credit(measures, valid, goal, block, discount=0.9):
    """Discounted changes in progress, balance and braking at future decisions.

    Compute only on the valid prefix. Include the event that ended the episode.
    Timing is inferred from the body's own past peak, never from a pose script.
    """
    ticks, _lanes, _ = measures.shape
    grid = torch.arange(0, ticks, block, device=measures.device)
    ends = (grid + block).clamp(max=ticks)
    seen = ends[:, None] <= valid
    failed = (grid[:, None] <= valid) & ~seen
    z = measures[:, :, 2]
    end_z = z[ends - 1]
    peak = z.cummax(0).values[ends - 1].clamp_min(0)
    approach = (peak / goal).clamp(max=1)
    ascent = ((peak - end_z) / goal).clamp(0, 1)
    # Vertical COM change in mm per 40 ms. A fast descent near depth
    # is worse than a controlled reversal. No commanded joint velocities.
    start_z = torch.cat((torch.zeros_like(end_z[:1]), end_z[:-1]))
    descent = ((end_z - start_z) / 20.0).clamp(0.0, 1.0)
    drift = measures[ends - 1, :, :2].abs().amax(-1) / 30.0
    slip = measures[ends - 1, :, 3] / 30.0
    imbalance = (drift.square() + slip.square()).clamp(max=2.0) / 2
    knee = (measures[ends - 1, :, 4:6] - measures[0, :, 4:6]).abs().amax(-1)
    restored = ascent * torch.exp(-knee / 5.0)
    potential = (
        0.4 * approach
        + 0.35 * ascent
        + 0.25 * restored
        - 0.18 * imbalance
        - 0.10 * approach.pow(4) * descent
    )
    before = torch.cat((torch.zeros_like(potential[:1]), potential[:-1]))
    delta = torch.where(seen, potential - before, 0.0) - 0.25 * failed
    # Only future changes are credited to each decision. Build the triangular
    # discount matrix on-device. A stopped lane contributes zero thereafter.
    d = torch.arange(len(grid), device=grid.device)
    distance = d[None, :] - d[:, None]
    matrix = discount ** distance.clamp_min(0).to(delta.dtype)
    return matrix.triu() @ delta


def normalize_pairs(values, active):
    if values.shape != active.shape or values.ndim != 2 or values.shape[1] % 2:
        raise ValueError("Expected decision-by-paired-batch values")
    a, b = values.float().chunk(2, dim=1)
    diff = (a - b) / 2.0
    both = torch.cat((diff, -diff), 1)
    rms = (both.square() * active).sum() / active.sum().clamp_min(1)
    return both / rms.sqrt().clamp_min(1e-6)


@torch.no_grad()
def attach(batch, goal, block, bounded, phase):
    o = batch.outcome
    data = o.pop("measures")
    z = data[:, :, 2]
    legacy = o["score"]
    bounded_score = terminal(
        o["hit"],
        o["depth"],
        o["valid"],
        len(data),
        goal,
        z[-50:].abs().amax(0),
        torch.diff(z[-51:], dim=0).abs().amax(0) * 100.0,
        (data[-50:, :, 4:6] - data[0, :, 4:6]).abs().amax((0, 2)),
    )
    if bounded:
        o["score"] = bounded_score
    a = advantages(o["score"])
    step = temporal_credit(data, o["valid"], goal, block)
    local = normalize_pairs(step, batch.active)
    if phase:
        o["decision_advantage"] = 0.5 * (a[None, :] + local)
    raw = batch.mean + batch.noise * batch.sigma
    mask = batch.active
    log = {
        "legacy_return": float(legacy.mean()),
        "bounded_return": float(bounded_score.mean()),
        "clipped_actions": float(
            (((raw < 0) | (raw > 1)).float().mean(-1) * mask).sum() / mask.sum()
        ),
        "positive_pair_gap": int((a > 0).sum()),
    }
    # Logging by elapsed time is descriptive only; it never enters the policy.
    for i, values in enumerate(local.tensor_split(4, dim=0)):
        part = mask.tensor_split(4, dim=0)[i]
        log[f"credit_abs_{i}"] = float(
            (part * values.abs()).sum() / part.sum().clamp_min(1)
        )
        log[f"active_{i}"] = int(part.sum())
    return log


class Objective:
    def __init__(self, arm, student, certificates, ids, device):
        self.bounded, self.phase, self.keep = ARMS[arm]
        net, meta = load_policy(student)
        self.block = meta["block"]
        self.goal = meta["goal"]
        self.spec = {
            "version": 1,
            "arm": arm,
            "certificates": sha(certificates),
            "anchor_weight": float(self.keep),
        }
        self.reference = (
            MusclePolicy(net).to(device).eval().requires_grad_(False)
            if self.keep
            else None
        )
        with certificates.open() as f:
            rows = [r for r in csv.DictReader(f) if r["policy"] == "student"]
        if (
            len(rows) != 256
            or len({r["case"] for r in rows}) != 256
            or any(
                float(r["sigma"])
                or not int(r["feedback"])
                or int(r["noise_seed"])
                or (int(r["success"]) and int(r["uninterrupted_ticks"]) != 461)
                for r in rows
            )
        ):
            raise ValueError("Use a complete clean native training panel")
        protected = {r["case"] for r in rows if int(r["success"])}
        if not protected.issubset(ids) or not protected:
            raise ValueError("Guard belongs to a different training split")
        self.protected = torch.tensor([k in protected for k in ids], device=device)
        self.spec["original_successes"] = len(protected)

    @torch.no_grad()
    def __call__(self, batch, indices):
        log = attach(batch, self.goal, self.block, self.bounded, self.phase)
        if self.keep:
            # Both policies observe the exact same rollout states. The reference
            # never controls a body or provides a reward at inference.
            old = self.reference
            context = old.context(batch.condition, batch.state[0])
            memory = None
            outputs = []
            for state in batch.state:
                action, memory = old(state, context, memory)
                outputs.append(action)
            ref = torch.stack(outputs)
            weight = self.protected[indices].float()
            batch.outcome.update(anchor=ref, anchor_weight=weight)
            active = batch.active * weight[None, :]
            log["protected_drift_rms"] = float(
                (
                    ((ref - batch.mean).square().mean(-1) * active).sum()
                    / active.sum().clamp_min(1)
                ).sqrt()
            )
        return log


def study(args):
    """Reuse a physical world across matched arms, reset the networks and RNG."""
    torch.set_num_threads(1)
    _, meta = load_policy(args.student)
    if len(set(args.arms)) != len(args.arms) or (args.resume and len(args.arms) != 1):
        raise ValueError("Use unique arms and one arm per resume")
    selected = geometric_exclusions(args.geometry, 512)
    plan = training(meta["conditions"], 512, excluded=selected)
    ids = labels(plan)
    first = time.monotonic()
    names = [args.output.parent / (args.output.name + "-" + arm) for arm in args.arms]
    if any(p.exists() for p in names):
        raise FileExistsError("Use an unused prefix")
    with worlds(plan, args.web, args.cache, args.device, 6, args.pairs) as shared:

        def reuse(cases, web, cache, device, threads, pairs, **options):
            if labels(cases) != ids or pairs != args.pairs or any(options.values()):
                raise ValueError("Shared physical layout changed")
            return nullcontext(shared)

        print(
            "physical setup", len(plan), len(ids), time.monotonic() - first, flush=True
        )
        for arm, out in zip(args.arms, names, strict=True):
            opt = argparse.Namespace(
                task="train",
                student=args.student,
                web=args.web,
                out=out,
                count=512,
                geometry=args.geometry,
                pairs=args.pairs,
                updates=args.updates,
                seed=args.seed,
                epochs=2,
                threads=6,
                lr=1e-6,
                layerwise=True,
                sigma=0.0006,
                max_kl=0.025,
                error=0.0,
                device=args.device,
                relative=False,
                recenter=False,
                context_only=False,
                recover_limits=False,
                compact=False,
                tile_pairs=None,
                slots=None,
                dynamics_only=False,
                cache=args.cache,
                save_every=4,
                optimizer=True,
                resume=args.resume,
                warm=None,
                keep=[j for j in (4, 8) if j < args.updates],
            )
            objective = Objective(
                arm, args.student, args.certificates, ids, shared[0].device
            )
            print("starting", arm, time.strftime("%H:%M:%S"), flush=True)
            run(opt, setup=reuse, objective=objective)
            del objective


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("certificates", type=Path)
    p.add_argument("--web", type=Path, default=Path("web"))
    p.add_argument("--cache", type=Path, default=Path("reset"))
    p.add_argument("--geometry", type=Path, default=Path("geometric-only.csv"))
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["full", "raw", "terminal", "free"]
    )
    study(p.parse_args())
