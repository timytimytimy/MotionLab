"""Unloaded PPO experiment with a shared CPU/CUDA tensor simulator."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from dip_backend import make_env, require_legacy_body
from dip_batch import Batch
from dip_batch_task import Support, VectorDip
from dip_train import TEST, actor_weights, conditions, update


def balanced_jobs(worlds, seed, index):
    """Each full stratum crosses direction, magnitude and onset."""
    grid = [(f, t) for t in (140, 260, 340, 450) for f in (0, 0, -6, 6, -12, 12)]
    rng = np.random.default_rng([seed, index, 2026])
    return [grid[i] for _ in range(worlds // 24) for i in rng.permutation(24)]


def training_prefix(episodes, remaining):
    """Keep whole trajectories, never select by success or cut an episode."""
    valid = 0
    for j, (row, _) in enumerate(episodes):
        if row["valid"]:
            valid += 1
            remaining -= row["steps"]
            if remaining <= 0 and valid >= 2:
                return j + 1
    return len(episodes)


def run(a):
    from concurrent.futures import ThreadPoolExecutor

    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    require_legacy_body()
    torch.set_num_threads(1)
    start = time.monotonic()
    out = a.folder
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(a.source / "decoder.npz", out / "decoder.npz")
    if a.probe_shallow:
        with np.load(out / "decoder.npz") as archive:
            prior = dict(archive)
        np.savez(out / "decoder.npz", **{**prior, "task": "shallow"})
    shutil.copy(
        a.evaluate or a.probe_shallow or a.source / "initial.zip", out / "initial.zip"
    )
    # Deserialize the policy while the independent native model is built.
    # Join before graph capture. Sampling RNGs are seeded after both loads.
    with ThreadPoolExecutor(max_workers=1) as pool:
        policy = pool.submit(PPO.load, out / "initial.zip", device=a.device)
        env = make_env(out / "decoder.npz", backend="cpu", reward_mode=a.reward)
        env.reset(seed=a.seed)
        model = policy.result()
    if a.neutral:
        # Remove learned descent and reversal commands. Retain only the
        # existing posture response, equally initialized in both phases.
        head = model.policy.action_net
        if model.num_timesteps or head.weight.shape != (4, 9):
            raise ValueError(
                "neutral ablation requires the original untrained four-output policy"
            )
        with torch.no_grad():
            head.weight[:2].zero_()
            head.bias[:2].zero_()
            torch.testing.assert_close(
                head.weight[2:, 0], head.weight[2:, 1], atol=0, rtol=0
            )
    if a.minibatch:
        model.batch_size = a.minibatch
    if a.minibatch or a.neutral:
        model.save(out / "initial.zip")
    model.set_logger(configure(folder=str(out), format_strings=[]))
    b = Batch(
        env,
        len(TEST) if a.evaluate else a.worlds,
        a.geometry,
        a.muscle,
        a.backend,
        support_factory=Support,
    )
    trace = None
    if a.profile:
        from dip_profile import GraphTrace

        trace = GraphTrace()
        with trace.capture():
            w = VectorDip(b, env, True)
    else:
        w = VectorDip(b, env, a.backend == "cuda")
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    for index in range(a.rounds):
        if trace:
            trace.samples.clear()
        obs = w.reset()
        b.retry_count = 0
        if a.probe_shallow:
            jobs = [(0, 200)] * b.n
        elif a.target_steps:
            jobs = balanced_jobs(b.n, a.seed, index)
        else:
            jobs = TEST if a.evaluate else conditions(rng, index) * (b.n // 6)
        seeds = [int(rng.integers(2**31)) for _ in jobs]
        loads = b.put(
            [
                [force if ms <= t * 10 < ms + 50 else 0 for force, ms in jobs]
                for t in range(w.horizon)
            ]
        )
        weight, bias, sigma = [
            torch.tensor(x, device=b.device) for x in actor_weights(model)
        ]
        noise = torch.tensor(
            np.stack(
                [
                    np.random.default_rng(seed).standard_normal(
                        (w.horizon, len(bias)), dtype=np.float32
                    )
                    for seed in seeds
                ],
                1,
            ),
            device=b.device,
        )
        if a.evaluate:
            noise.zero_()
        if b.cuda:
            torch.cuda.synchronize()
        t0 = time.monotonic()
        states = [obs]
        actions = []
        rewards = []
        reports = []
        policy_s = 0.0
        with torch.no_grad():
            for t in range(w.horizon):
                if trace:
                    torch.cuda.synchronize()
                    before = time.monotonic()
                action = obs @ weight.T + bias + sigma * noise[t]
                if trace:
                    torch.cuda.synchronize()
                    policy_s += time.monotonic() - before
                obs, r, end, cut, success = w.step(action, loads[t])
                if trace:
                    trace.sample()
                states.append(obs)
                actions.append(action)
                rewards.append(r.float())
                reports.append(
                    torch.stack(
                        [
                            end | cut,
                            w.invalid,
                            cut,
                            success,
                            w.lock,
                            w.peak,
                            w.qp_error,
                            *b.errors.T,
                        ],
                        1,
                    )
                )
                if (t + 1) % 25 == 0:
                    print(
                        "step",
                        t + 1,
                        "finished",
                        int(w.done.sum()),
                        "retries",
                        getattr(b, "retry_count", 0),
                        "s",
                        round(time.monotonic() - t0, 2),
                        flush=True,
                    )
                if w.done.all().item():
                    break
                # Finished worlds are padding only, excluded at the first terminal state.
                for name, initial in zip(b.state[:6], b.init, strict=True):
                    x = getattr(b, name)
                    x.copy_(torch.where(w.done[:, None], initial, x))
                b.errors.masked_fill_(w.done[:, None], 0.0)
        st, act, rew, report = [
            torch.stack(x).cpu().numpy() for x in [states, actions, rewards, reports]
        ]
        sample = time.monotonic() - t0
        episodes = []
        for i, ((force, ms), seed) in enumerate(zip(jobs, seeds, strict=True)):
            k = int(report[:, i, 0].argmax()) + 1
            _, invalid, cut, win, _lock, peak, qp, *errors = report[k - 1, i]
            row = {
                "force_N": force,
                "start_ms": ms,
                "seed": seed,
                "steps": k,
                "valid": not invalid,
                "cut": bool(cut),
                "success": bool(win),
                "peak_mm": peak * 1000,
                "qp": float(qp),
                "errors": errors,
                "reason": "invalid"
                if invalid
                else "timeout"
                if cut
                else "recovered"
                if win
                else "fall",
                "lock": int(report[:k, i, 4].max()),
            }
            data = {
                "states": st[: k + 1, i],
                "actions": act[:k, i],
                "rewards": rew[:k, i],
            }
            path = out / f"r{index:02}-{i}"
            path.with_suffix(".json").write_text(json.dumps(row))
            np.savez(path, **data)
            episodes.append((row, data))
        rows = [r for r, _ in episodes]
        if a.evaluate or a.probe_shallow:
            (out / "summary.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False)
            )
            print(
                [
                    (r["force_N"], r["reason"], r["lock"], round(r["peak_mm"], 3))
                    for r in rows
                ]
            )
            break
        update_start = time.monotonic()
        used = len(episodes)
        if a.target_steps:
            # Stop on a complete episode. Preserve the full vector batch
            # for reproducible CUDA inference and report discarded samples.
            remaining = a.target_steps - model.num_timesteps
            used = training_prefix(episodes, remaining)
        n = update(model, episodes[:used], bulk=True)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        save_start = time.monotonic()
        model.save(out / f"policy-{index + 1}")
        if b.cuda:
            torch.cuda.synchronize()
        now = time.monotonic()
        log = {
            "round": index + 1,
            "optimizer_seed": a.seed,
            "reward_mode": a.reward,
            "retries": getattr(b, "retry_count", 0),
            "tile": bool(b.cuda and b.solve.tile),
            "backend": a.backend,
            "device": str(model.device),
            "worlds": b.n,
            "accepted": n,
            "used_prefix": used,
            "target_steps": a.target_steps,
            "neutral": a.neutral,
            "minibatch": model.batch_size,
            "optimizer_steps": int(
                next(iter(model.policy.optimizer.state.values()), {}).get("step", 0)
            ),
            "sampled": sum(r["steps"] for r in rows),
            "invalid_episodes": sum(not r["valid"] for r in rows),
            "trained": model.num_timesteps,
            "sample_s": sample,
            "archive_s": update_start - t0 - sample,
            "update_s": save_start - update_start,
            "save_s": now - save_start,
            "profiled": bool(trace),
            "fps": n / sample,
            "round_s": now - t0,
            "round_fps": n / (now - t0),
            "total_s": now - start,
            "total_fps": model.num_timesteps / (now - start),
            "results": [
                [r[k] for k in ("force_N", "start_ms", "reason", "lock")] for r in rows
            ],
        }
        if trace:
            log["graph_ms"] = trace.report()
            log["policy_sync_s"] = policy_s
            print(log["graph_ms"], flush=True)
        with (out / "updates.jsonl").open("a") as f:
            print(json.dumps(log), file=f)
        print(json.dumps(log), flush=True)
        if a.target_steps and model.num_timesteps >= a.target_steps:
            break
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["source", "folder", "geometry"]:
        p.add_argument(k, type=Path)
    p.add_argument("--muscle", type=Path)
    p.add_argument(
        "--evaluate", type=Path, help="frozen SB3 zip for the seven held-out pushes"
    )
    p.add_argument(
        "--probe-shallow",
        type=Path,
        help="sample one noisy 120 mm batch from this checkpoint without pushes or updates",
    )
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--profile",
        action="store_true",
        help="record CUDA Graph stage times separately from benchmark runs",
    )
    p.add_argument("--worlds", type=int, default=18)
    p.add_argument(
        "--neutral",
        action="store_true",
        help="erase preexisting muscle synergy requests before PPO",
    )
    p.add_argument(
        "--minibatch",
        type=int,
        default=0,
        help="override optimizer batch size, zero keeps source",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--target-steps",
        type=int,
        default=0,
        help="fixed balanced perturbations, stop at complete episode after this many valid steps; rounds remains a safety cap",
    )
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--reward", choices=["A", "B", "C"], default="A")
    a = p.parse_args()
    if a.probe_shallow and (
        a.target_steps or a.evaluate or a.minibatch or a.neutral or a.rounds != 1
    ):
        p.error(
            "shallow sampling requires one independent batch without training options"
        )
    if a.worlds < 6 or a.worlds % 6 or a.rounds < 1:
        p.error("complete groups of six and positive rounds required")
    if a.backend == "cuda" and not a.muscle:
        p.error("CUDA requires --muscle")
    if a.target_steps < 0 or a.target_steps and (a.worlds % 24 or a.evaluate):
        p.error("step budget requires training with complete 24-world strata")
    if a.minibatch and (a.minibatch < 2 or a.evaluate):
        p.error("minibatch requires training and at least two samples")
    if a.neutral and a.evaluate:
        p.error("neutral is a training initialization")
    if a.profile and (a.backend != "cuda" or a.evaluate):
        p.error("profiling requires CUDA training")
    run(a)
