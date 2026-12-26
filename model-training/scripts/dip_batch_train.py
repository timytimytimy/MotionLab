"""Unloaded PPO experiment with a shared CPU/CUDA tensor simulator."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from dip_backend import make_env
from dip_batch import Batch
from dip_batch_task import Support, VectorDip
from dip_train import TEST, actor_weights, conditions, update


def run(a):
    from concurrent.futures import ThreadPoolExecutor

    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(1)
    start = time.monotonic()
    out = a.folder
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(a.source / "decoder.npz", out / "decoder.npz")
    shutil.copy(a.evaluate or a.source / "initial.zip", out / "initial.zip")
    # Deserialize the policy while the independent native model is built.
    # Join before graph capture. Sampling RNGs are seeded after both loads.
    with ThreadPoolExecutor(max_workers=1) as pool:
        policy = pool.submit(PPO.load, out / "initial.zip", device=a.device)
        env = make_env(out / "decoder.npz", backend="cpu", reward_mode=a.reward)
        env.reset(seed=a.seed)
        model = policy.result()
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
        if a.evaluate:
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
        n = update(model, episodes, bulk=True)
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
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["source", "folder", "geometry"]:
        p.add_argument(k, type=Path)
    p.add_argument("--muscle", type=Path)
    p.add_argument(
        "--evaluate", type=Path, help="frozen SB3 zip for the seven held-out pushes"
    )
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--profile",
        action="store_true",
        help="record CUDA Graph stage times separately from benchmark runs",
    )
    p.add_argument("--worlds", type=int, default=18)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--reward", choices=["A", "B", "C"], default="A")
    a = p.parse_args()
    if a.worlds < 6 or a.worlds % 6 or a.rounds < 1:
        p.error("complete groups of six and positive rounds required")
    if a.backend == "cuda" and not a.muscle:
        p.error("CUDA requires --muscle")
    if a.profile and (a.backend != "cuda" or a.evaluate):
        p.error("profiling requires CUDA training")
    run(a)
