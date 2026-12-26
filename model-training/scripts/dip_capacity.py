"""Matched PPO capacity probes. The simulator, reward and acceptance stay unchanged."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from dip_backend import make_env
from dip_batch import Batch
from dip_batch_task import Support, VectorDip
from dip_batch_train import balanced_jobs
from dip_train import TEST, update
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure


def extend(base, A, names, teacher, shuffle):
    old = list(teacher["names"])
    if (
        len(set(old)) != len(old)
        or len(set(names)) != len(names)
        or set(old) - set(names)
    ):
        raise ValueError("ambiguous muscle mapping")
    rows = [list(names).index(k) for k in old]
    W = teacher["factor"]
    if shuffle:
        W = np.random.default_rng(77).permutation(W)
    Y = A[:, rows] @ W
    Q = np.linalg.qr(base.T)[0]
    u, s, _ = np.linalg.svd(Y - Q @ (Q.T @ Y), full_matrices=False)
    if s[7] < 1e-9:
        raise ValueError("insufficient rank")
    return np.vstack([base, u[:, :8].T * np.linalg.norm(base[0])])


def inputs(w, x, rich):
    if not rich:
        return x
    q = (w.b.q[:, w.pos] - w.q0) / w.span
    v = w.b.v[:, w.vel] * 0.1 / w.span
    return torch.cat(
        [x, (10 * q).clamp(-5, 5).float(), (10 * v).clamp(-5, 5).float()], 1
    )


def rollout(w, groups, jobs, train, seed):
    b = w.b
    obs = w.reset()
    b.retry_count = 0
    width = len(jobs)
    loads = b.put(
        [
            [f if ms <= 10 * t < ms + 50 else 0 for f, ms in jobs] * len(groups)
            for t in range(w.horizon)
        ]
    )
    reports = []
    for g in groups:
        g.states, g.actions, g.rewards = [], [], []
        g.rng = torch.Generator(device=b.device).manual_seed(seed)
    for t in range(w.horizon):
        action = obs.new_zeros(b.n, len(w.basis) + 2)
        active = ~w.done
        for g in groups:
            if t % g.hold == 0:
                state = inputs(w, obs, g.rich)[g.rows][:, g.columns]
                state = state.masked_fill(w.done[g.rows, None], 0.0)
                g.states.append(state)
                dist = g.model.policy.get_distribution(state).distribution
                noise = torch.randn(dist.loc.shape, device=b.device, generator=g.rng)
                noise[train:] = 0
                g.actions.append(dist.loc + dist.scale * noise)
                g.rewards.append(obs.new_zeros(width))
            action[g.rows][:, g.indices] = g.actions[-1] * g.scale + g.center
        action.masked_fill_(w.done[:, None], 0.0)
        w.filtered.masked_fill_(w.done[:, None], 0.0)
        w.mult.masked_fill_(w.done[:, None], 0.0)
        obs, r, end, cut, win = w.step(action, loads[t])
        for g in groups:
            g.rewards[-1] += torch.where(active, r.float(), 0.0)[g.rows] * (
                0.995 ** (t % g.hold)
            )
        reports.append(
            torch.stack([end | cut, w.invalid, cut, win, w.peak, w.lock, w.qp_error], 1)
        )
        if (t + 1) % 30 == 0:
            print(
                "frame",
                t + 1,
                "retries",
                b.retry_count,
                "done",
                int(w.done.sum()),
                flush=True,
            )
        if w.done.all().item():
            break
        if t + 1 < w.horizon:
            for name, initial in zip(b.state[:6], b.init, strict=True):
                x = getattr(b, name)
                x.copy_(torch.where(w.done[:, None], initial, x))
            b.errors.masked_fill_(w.done[:, None], 0.0)
    report = torch.stack(reports).cpu().numpy()
    for g in groups:
        g.states.append(inputs(w, obs, g.rich)[g.rows][:, g.columns])
        st, act, rew = [
            torch.stack(x).cpu().numpy() for x in (g.states, g.actions, g.rewards)
        ]
        g.episodes = split(st, act, rew, report[:, g.rows], g.hold)


def split(st, act, rew, report, hold):
    episodes = []
    for i in range(report.shape[1]):
        k = int(report[:, i, 0].argmax()) + 1
        done, invalid, cut, win, peak, lock, qp = report[k - 1, i]
        if not done:
            raise ValueError("unfinished rollout")
        n = (k + hold - 1) // hold
        row = {
            "valid": not invalid,
            "cut": bool(cut),
            "success": bool(win),
            "steps": n,
            "frames": k,
            "peak_mm": float(1000 * peak),
            "lock": int(lock),
            "qp": float(qp),
        }
        episodes.append(
            (
                row,
                {
                    "states": st[: n + 1, i],
                    "actions": act[:n, i],
                    "rewards": rew[:n, i],
                },
            )
        )
    return episodes


def run(a):
    if (
        a.hold < 1
        or a.rounds < 1
        or not 0 < a.explore < np.inf
        or len(set(a.arms)) != len(a.arms)
    ):
        raise ValueError("invalid hold, rounds, exploration scale or repeated arm")
    torch.set_num_threads(1)
    a.folder.mkdir(parents=True, exist_ok=False)
    path = a.source / "decoder.npz"
    env = make_env(path, backend="cpu", reward_mode="C")
    env.reset(seed=a.seed)
    b = Batch(
        env,
        (a.worlds + len(TEST) + 1) * len(a.arms),
        a.geometry,
        a.muscle,
        a.backend,
        support_factory=Support,
    )
    w = VectorDip(b, env, a.backend == "cuda")
    if w.horizon % a.hold or a.worlds % 24 or a.worlds < 24:
        raise ValueError("incomplete strata or hold")
    original = w.basis.cpu().numpy()
    gain = (
        PPO.load(a.source / "initial.zip", device="cpu")
        .policy.action_net.weight[2:, 0]
        .detach()
    )

    groups = []
    blocks = [original]
    width = a.worlds + len(TEST) + 1
    start = time.monotonic()
    for i, arm in enumerate(a.arms):
        out = a.folder / arm
        out.mkdir()
        rich = arm != "compact"
        basis = original
        if arm in ("transfer", "shuffle"):
            basis = extend(
                original,
                w.A.cpu().numpy(),
                np.load(path)["names"],
                np.load(a.factor),
                arm == "shuffle",
            )
        w.basis = b.put(basis)
        size = inputs(w, w.reset(), rich).shape[1]
        dim = len(basis) + 2
        env.observation_space = Box(-np.inf, np.inf, (size,), np.float32)
        env.action_space = Box(
            -np.finfo(np.float32).max, np.finfo(np.float32).max, (dim,), np.float32
        )
        hold = 1 if arm == "fast" else a.hold
        model = PPO(
            "MlpPolicy",
            env,
            device=a.backend,
            seed=a.seed,
            learning_rate=0.0003,
            n_steps=1024,
            batch_size=1024,
            n_epochs=4,
            target_kl=0.012,
            gamma=0.995**hold,
            gae_lambda=0.97**hold,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
        )
        model.set_logger(configure(folder=str(out), format_strings=[]))
        with torch.no_grad():
            head = model.policy.action_net
            head.weight.zero_()
            head.bias.zero_()
            center = torch.zeros_like(head.bias)
            center[-2:].copy_(gain)
            scale = torch.full_like(center, a.explore * np.sqrt(2 / len(basis)))
            scale[-2:] = np.exp(-5)
        np.savez(
            out / "interface.npz",
            basis=basis,
            center=center.cpu().numpy(),
            scale=scale.cpu().numpy(),
            rich=rich,
            hold=hold,
            names=np.load(path)["names"],
        )
        model.save(out / "policy-0")
        offset = sum(map(len, blocks))
        blocks.append(basis[2:])
        axes = [0, 1] + list(range(offset, offset + len(basis) - 2))
        groups.append(
            SimpleNamespace(
                center=center,
                scale=scale,
                arm=arm,
                rich=rich,
                hold=hold,
                model=model,
                rows=slice(i * width, (i + 1) * width),
                axes=axes,
                out=out,
                size=size,
                dim=dim,
            )
        )
    w.basis = b.put(np.vstack(blocks))
    w.goal = b.put(([float(w.goal)] * (width - 1) + [0.12]) * len(groups))
    for g in groups:
        g.indices = g.axes + [len(w.basis), len(w.basis) + 1]
        g.columns = list(range(7)) + [7 + i for i in g.axes]
        if g.rich:
            g.columns += list(
                range(7 + len(w.basis), 7 + len(w.basis) + 2 * len(w.pos))
            )
    for j in range(a.rounds + 1):
        train = a.worlds if j < a.rounds else 0
        if not train:
            for g in groups:
                g.model = PPO.load(g.out / f"policy-{j}.zip", device=a.backend)
        jobs = balanced_jobs(a.worlds, a.seed, j) + TEST + [(0, 200)]
        with torch.no_grad():
            rollout(w, groups, jobs, train, a.seed + j)
        for g in groups:
            arm, model, size, dim, out, hold = (
                g.arm,
                g.model,
                g.size,
                g.dim,
                g.out,
                g.hold,
            )
            episodes = g.episodes
            shallow = episodes[-1][0]
            episodes = episodes[:-1]
            rows = [row for row, _ in episodes]
            sample = rows[:train]
            peak = [r["peak_mm"] for r in sample]
            rec = {
                "shallow": shallow,
                "arm": arm,
                "index": j,
                "obs": size,
                "dim": dim,
                "hold": hold,
                "valid": sum(r["valid"] for r in sample),
                "wins": sum(r["success"] for r in sample),
                "frames": sum(r["frames"] for r in sample),
                "peak": np.percentile(peak, [50, 95, 100]).tolist() if train else [],
                "test": rows[-len(TEST) :],
                "start": episodes[-len(TEST)][1]["actions"][0].tolist(),
            }
            np.savez(out / f"clean-{j}", **episodes[-len(TEST)][1])
            if train and rec["valid"] >= 2:
                rec["used"] = update(model, episodes[:train], bulk=True)
                rec["adam"] = int(
                    next(iter(model.policy.optimizer.state.values()))["step"]
                )
                model.save(out / f"policy-{j + 1}")
            rec["seconds"] = time.monotonic() - start
            with (out / "results.jsonl").open("a") as f:
                print(json.dumps(rec), file=f)
            print(
                arm,
                j,
                rec["valid"],
                rec["wins"],
                np.round(rec["peak"], 2),
                round(rec["test"][0]["peak_mm"], 3),
                sum(r["success"] for r in rec["test"]),
                rec.get("adam"),
                round(rec["seconds"], 2),
                flush=True,
            )
            if train and rec["valid"] < 2:
                model.save(out / f"policy-{j + 1}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "folder", "geometry", "muscle", "factor"):
        p.add_argument(key, type=Path)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--worlds", type=int, default=48)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--explore", type=float, default=0.035)
    p.add_argument("--hold", type=int, default=5)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["compact", "rich", "fast", "transfer", "shuffle"],
        default=["rich", "transfer", "shuffle", "compact", "fast"],
    )
    run(p.parse_args())
