"""Full-body batched rollouts; never label an invalid transition as a fall."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from high_knee import HIP_SPACING
from lifters_env import Worlds
from squat_bank import configure
from web_ppo import (
    EndToEnd,
    fingerprint,
    load,
    model_id,
    objective,
    restore_policy,
    returns,
    setup,
    stability,
    update,
)


@torch.no_grad()
def rollout(w, p, reps, train, save=None):
    w.reset()
    tic = time.monotonic()
    b = w.b
    records = []
    first_errors = b.errors[0].clone()
    poses = [b.q[0].clone()]
    acts = [b.act[0].clone()]
    for i in range(300 * reps):
        x = w.observe()
        dist, v = w.infer.distribution(p, x) if hasattr(w, "infer") else p(x)
        raw = dist.sample() if train else dist.mean
        enabled = ~w.done
        report = w.step(raw, reps)
        first_errors = torch.where(enabled[0], b.errors[0], first_errors)
        records.append(
            (
                x,
                raw,
                dist.log_prob(raw).sum(1),
                dist.mean,
                dist.scale,
                v,
                report,
                enabled,
            )
        )
        poses.append(b.q[0].clone())
        acts.append(b.act[0].clone())
        if (i + 1) % 25 == 0:
            print(
                "step",
                i + 1,
                "ended",
                w.done.sum().item(),
                "retries",
                getattr(b, "retry_count", 0),
                flush=True,
            )
        if w.done.all():
            break
        # Inactive lanes never re-enter the batch. Restore only terminated
        # lanes to a valid reset state to avoid contaminating batched solves.
        for key, initial in zip(b.state[:6], b.init, strict=True):
            a = getattr(b, key)
            a.copy_(torch.where(w.done[:, None], initial, a))
        b.errors.masked_fill_(w.done[:, None], 0.0)
    x, raw, lp, mu, sigma, value, report, mask = [
        torch.stack(col, 1) for col in zip(*records, strict=True)
    ]
    end = mask.sum(1).cpu().numpy()
    data = report.cpu().numpy()
    target = np.zeros(data.shape[:2], dtype=float)
    reasons = []
    scores = []
    peaks = []
    gaps = []
    repeats = []
    for j, n in enumerate(end):
        dep, speed, feet, gap, asym, lock, slip, fall, success, valid = data[j, :n].T
        if not valid.all():
            mask[j] = False
            reasons.append("invalid")
            continue
        reasons.append(
            "fall" if fall[-1] else "recovered" if success.sum() >= reps else "timeout"
        )
        start = 0
        for stop in sorted({*(np.where(success)[0] + 1), n}):
            region = slice(start, stop)
            r = objective(
                dep[region],
                speed[region],
                feet[region].astype(bool),
                gap[region],
                asym[region],
                w.goal * 1000,
                "recovered" if success[stop - 1] else reasons[-1],
            )
            target[j, region] = r + stability(lock[region], slip[region])
            start = stop
        scores.append(target[j, :n].sum())
        peaks.append(dep.max())
        gaps.append(gap.min())
        repeats.append(int(success.sum()))
        target[j, :n] = returns(target[j, :n]).numpy()
    if save:
        n = end[0]
        np.savez(
            save,
            qpos=torch.stack(poses[: n + 1]).cpu().numpy(),
            act=torch.stack(acts[: n + 1]).cpu().numpy(),
            depth=data[0, :n, 0],
            reason=reasons[0],
            names=w.names,
            knee_model=model_id(),
            metrics=data[0, :n],
            errors=first_errors.cpu().numpy(),
            hip_spacing_pct=HIP_SPACING.get(),
            context=w.cond[0].cpu().numpy(),
        )
    result = {
        "hip_spacing_mm": float(w.cond[0, 1]) * 1000,
        "reward": float(np.mean(scores)) if scores else None,
        "mean_depth": float(np.mean(peaks)) if peaks else None,
        "mean_gap": float(np.mean(gaps)) if gaps else None,
        "repetitions": sum(repeats),
        "steps": int(mask.sum()),
        "attempted": int(end.sum()),
        "outcomes": {s: reasons.count(s) for s in set(reasons)},
        "first": reasons[0],
        "peak": float(data[0, : end[0], 0].max()),
        "lock": float(data[0, : end[0], 5].max()),
        "seconds": time.monotonic() - tic,
    }
    y = b.put(target)
    return result, tuple(item[mask] for item in (x, raw, lp, mu, sigma, y - value, y))


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    ck = load(a.source)
    if ck.get("observation") != "wrap64":
        raise ValueError("use rebased BC")
    from lifters_direct import Direct

    p = (Direct if a.direct else EndToEnd)(ck["state"], a.noise).to(a.device)
    if not all(v.requires_grad for v in p.parameters()):
        raise ValueError("expected all policy parameters trainable")
    source_hash = fingerprint(a.source)
    if a.checkpoint:
        saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if saved.get("source") != source_hash:
            raise ValueError("checkpoint uses different BC centers")
        if a.direct:
            if (
                saved.get("kind") != "direct"
                or saved["knee_model"] != model_id()
                or a.budget
            ):
                raise ValueError("direct checkpoint evaluation only")
            p.load_state_dict(saved["policy"])
        else:
            restore_policy(p, a.checkpoint)
    opt = torch.optim.Adam(p.parameters(), lr=1e-5, eps=1e-5)
    a.out.mkdir(parents=True, exist_ok=False)
    total = 0
    start = 1
    torch.manual_seed(a.seed)
    if a.checkpoint and a.budget:
        opt.load_state_dict(saved["optimizer"])
        start, total = saved["epoch"] + 1, saved["total"]
        if total >= a.budget:
            raise ValueError("budget already reached")
        if a.device == "cuda":
            torch.cuda.set_rng_state(saved["rng"])
        else:
            torch.set_rng_state(saved["rng"])
    cache = {}
    for epoch in range(start, 100000):
        task = a.tasks[(epoch - 1) % len(a.tasks)]
        stance, g = task.split("@")
        if task not in cache:
            # setup seeds torch internally. Preserve the on-policy noise stream.
            with torch.random.fork_rng(devices=[0] if a.device == "cuda" else []):
                t = setup(int(g), stance)
            try:
                e = t.env
                e.reset(seed=7)
                configure(e)
                np.testing.assert_array_equal(e.session.names, ck["names"])
                w = Worlds(
                    t,
                    int(g),
                    a.worlds,
                    a.device,
                    a.geometry,
                    a.muscle,
                    a.device == "cuda" and not a.contact_graph,
                )
                if a.accelerate:
                    from lifters_inference import GraphInference

                    w.accelerate(contact_graph=a.contact_graph)
                    w.infer = GraphInference(p, w.observe())
                w.names = list(e.session.names)
                cache[task] = w
            finally:
                e.close()
        w = cache[task]
        tic = time.monotonic()
        result, batch = rollout(
            w, p, a.reps, bool(a.budget), a.out / f"episode-{epoch}.npz"
        )
        total += result["steps"]
        print(task, result, flush=True)
        if a.budget:
            if not result["steps"]:
                raise RuntimeError("no certified episodes")
            if total > a.budget:
                # Keep complete trajectories for return estimation. Randomly
                # thin only the final update to respect the exact step budget.
                n = result["steps"] - (total - a.budget)
                idx = torch.randperm(result["steps"], device=a.device)[:n]
                batch = tuple(z[idx] for z in batch)
                total = a.budget
                result["used"] = n
            result["ppo"] = update(p, opt, [batch], separate=True)
            torch.save(
                {
                    "epoch": epoch,
                    "knee_model": model_id(),
                    "policy": p.state_dict(),
                    "total": total,
                    "source": source_hash,
                    "optimizer": opt.state_dict(),
                    "rng": torch.cuda.get_rng_state()
                    if a.device == "cuda"
                    else torch.get_rng_state(),
                },
                a.out / "pending.pt",
            )
            (a.out / "pending.pt").replace(a.out / "latest.pt")
        result.update(
            epoch=epoch, total=total, task=task, elapsed=time.monotonic() - tic
        )
        with (a.out / "curve.jsonl").open("a") as f:
            print(json.dumps(result), file=f)
        if (a.budget and total >= a.budget) or (not a.budget and epoch >= len(a.tasks)):
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--muscle", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--noise", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tasks", nargs="+", default=["520-30@400"])
    parser.add_argument(
        "--hip-spacing-pct", type=int, choices=(95, 100, 105), default=100
    )
    parser.add_argument("--accelerate", action="store_true")
    parser.add_argument(
        "--contact-graph",
        action="store_true",
        help="experimental coupled acceleration and reaction warm start",
    )
    args = parser.parse_args()
    if args.contact_graph:
        args.accelerate = True
    if args.accelerate and (args.device != "cuda" or not args.direct):
        parser.error("accelerated replay needs a CUDA direct policy")
    if args.direct and not args.checkpoint:
        parser.error("missing direct checkpoint")
    if args.hip_spacing_pct != 100 and args.budget:
        parser.error("hold-out proportions are for evaluation only")
    token = HIP_SPACING.set(args.hip_spacing_pct)
    try:
        run(args)
    finally:
        HIP_SPACING.reset(token)
