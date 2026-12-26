"""Continuous residual PPO for unloaded muscle control. Units: 10 ms per frame."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from dip_backend import make_env
from dip_batch import Batch
from dip_batch_task import Support, VectorDip
from dip_capacity import extend, inputs
from dip_train import actor_weights, update
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

HOLD = 10
GAMMA = 0.997
LEVELS = (
    35,
    40,
    42,
    44,
    47,
    51,
    56,
    62,
    70,
    80,
    95,
    105,
    120,
    145,
    175,
    210,
    250,
    285,
    321,
)
PROBES = (35, 40, 43, 45, 50, 60, 80, 120, 321)
PUSHES = (0, -4, 4, -8, 8)


def advance(level, history, rate):
    window = (history + [rate])[-2:]
    if len(window) == 2:
        if min(window) >= 0.6 and level + 1 < len(LEVELS):
            return level + 1, []
        if max(window) < 0.15 and level > 0:
            return level - 1, []
    return level, window


def schedule(n, level, seed, index):
    rng = np.random.default_rng([seed, index])
    frontier = LEVELS[level]
    depths = rng.integers(max(25, frontier - 5), frontier + 1, n)
    depths[: n // 4] = rng.choice(LEVELS[: level + 1], n // 4)
    depths[n // 4 : n // 2] = frontier
    depths[n // 2 : 3 * n // 4] = LEVELS[min(level + 1, len(LEVELS) - 1)]
    forces = rng.choice([0, 0, 0, -4, 4, -8, 8], n)
    onset = rng.choice([15, 25, 35, 45], n)
    jobs = list(zip(depths.tolist(), forces.tolist(), onset.tolist(), strict=True))
    rng.shuffle(jobs)
    return jobs + [(d, f, 31) for d in PROBES for f in PUSHES]


def potential(drop, goal, bottom, lock):
    # Continued progress before the knee/support gate, no standing bonus.
    descent = (drop / goal).clamp(-0.2, 1.0)
    ascent = 1 - (drop.abs() / goal).clamp(0, 1.5)
    return torch.where(bottom, 1.5 + ascent + 0.5 * lock / 50, descent)


def segment(states, actions, rewards, k, kind):
    # A solver rejection cannot label the action. Bootstrap at the last
    # fully verified decision boundary. A certified range violation ends
    # at the prior state, without exposing the rejected observation.
    n = (k - 1) // HOLD if kind == "solver" else (k + HOLD - 1) // HOLD
    if not n:
        return None
    x = states[: n + 1].copy()
    if kind == "range":
        x[-1] = x[-2]
    d = {"states": x, "actions": actions[:n], "rewards": rewards[:n]}
    if not all(np.isfinite(v).all() for v in d.values()):
        raise ValueError("nonfinite sample")
    return {"steps": n, "cut": kind in ("solver", "timeout"), "valid": True}, d


def features(w, obs):
    return torch.cat([inputs(w, obs, True), (w.goal[:, None] / 0.04).float()], 1)


@torch.no_grad()
def collect(w, model, prior, jobs, train, generator):
    b = w.b
    w.goal = b.put([d * 0.001 for d, f, t in jobs])
    obs = w.reset()
    b.retry_count = 0
    weight, bias, scale = prior
    zero = obs.new_zeros(b.n)
    loads = b.put(
        [[f if s <= t < s + 5 else 0 for _, f, s in jobs] for t in range(w.horizon)]
    )
    states, acts, rewards, log = [], [], [], []
    score = potential(w.drop, w.goal, w.bottom, w.lock)
    for t in range(w.horizon):
        alive = ~w.done
        if not t % HOLD:
            state = features(w, obs).masked_fill(w.done[:, None], 0)
            dist = model.policy.get_distribution(state).distribution
            z = dist.loc.clone()
            z[:train] += dist.scale[:train] * torch.randn(
                (train, len(scale)), device=b.device, generator=generator
            )
            states.append(state)
            acts.append(z)
            rewards.append(zero.clone())
        # Existing learned search checkpoint is fixed. Only the new policy
        # sees target depth explicitly. Its residual is held for 100 ms.
        command = z * scale
        command[:, [0, 1, -2, -1]] += obs[:, :9] @ weight.T + bias
        command.masked_fill_(~alive[:, None], 0)
        w.mult.masked_fill_(~alive[:, None], 0)
        w.filtered.masked_fill_(~alive[:, None], 0)
        last = w.last
        obs, _, end, cut, win = w.step(command, loads[t])
        new = potential(w.drop, w.goal, w.bottom, w.lock)
        cost = 0.005 * b.act.square().mean(1) + 0.01 * (w.last - last).square().mean(1)
        r = new - score + 3 * win - 2 * w.fall - cost
        score = new
        # Only classify as a task boundary if all other checks passed.
        trustworthy = (
            (b.errors < w.bounds).all(1)
            & (w.qp_error < 1e-8)
            & torch.isfinite(obs).all(1)
        )
        c = b.constraints
        limit = (
            c.limited & ((b.q[:, 7:] < c.range[:, 0]) | (b.q[:, 7:] > c.range[:, 1]))
        ).any(1)
        boundary = w.invalid & trustworthy & limit
        r = torch.where(w.invalid, torch.where(boundary, -2.0, 0.0), r)
        rewards[-1] += torch.where(alive, r.float(), 0.0) * GAMMA ** (t % HOLD)
        log.append(
            torch.stack(
                [end | cut, w.invalid, boundary, cut, win, w.peak, w.lock, w.bottom], 1
            )
        )
        if w.done.all().item():
            break
        if t + 1 < w.horizon:
            for key, start in zip(b.state[:6], b.init, strict=True):
                x = getattr(b, key)
                x.copy_(torch.where(w.done[:, None], start, x))
            b.errors.masked_fill_(w.done[:, None], 0.0)
    states.append(features(w, obs))
    st, act, rew, report = [
        torch.stack(x).cpu().numpy() for x in (states, acts, rewards, log)
    ]
    rows = []
    episodes = []
    for i, (depth, force, onset) in enumerate(jobs):
        k = int(report[:, i, 0].argmax()) + 1
        done, invalid, boundary, cut, win, peak, _lock, bottom = report[k - 1, i]
        if not done:
            raise RuntimeError("incomplete")
        kind = (
            "range"
            if boundary
            else "solver"
            if invalid
            else "timeout"
            if cut
            else "win"
            if win
            else "fall"
        )
        count = 0
        if i < train:
            sample = segment(st[:, i], act[:, i], rew[:, i], k, kind)
            if sample:
                episodes.append(sample)
                count = sample[0]["steps"]
        rows.append(
            {
                "depth": depth,
                "force": force,
                "onset": onset,
                "kind": kind,
                "frames": k,
                "peak": round(float(peak) * 1000, 3),
                "lock": int(report[:k, i, 6].max()),
                "bottom": bool(bottom),
                "decisions": count,
            }
        )
    return rows, episodes


def run(a):
    torch.set_num_threads(1)
    out = a.out
    out.mkdir(parents=True, exist_ok=a.resume is not None)
    env = make_env(a.source / "decoder.npz", backend="cpu", reward_mode="A")
    env.reset(seed=a.seed)
    n = a.worlds
    b = Batch(
        env,
        n + len(PROBES) * len(PUSHES),
        a.geometry,
        a.muscle,
        a.backend,
        support_factory=Support,
    )
    w = VectorDip(b, env, a.backend == "cuda")
    old = PPO.load(a.source / "initial.zip", device="cpu")
    weight, bias, _ = actor_weights(old)
    basis = extend(
        w.basis.cpu().numpy(),
        w.A.cpu().numpy(),
        np.load(a.source / "decoder.npz")["names"],
        np.load(a.factor),
        False,
    )
    w.basis = b.put(basis)
    scale = np.array([0.025, 0.025] + [0.0025] * 8 + [0.006, 0.006], np.float32)
    prior = tuple(torch.as_tensor(x, device=b.device) for x in (weight, bias, scale))
    gen = torch.Generator(device=b.device).manual_seed(a.seed)
    w.goal = b.put([0.04] * b.n)
    width = features(w, w.reset()).shape[1]
    env.observation_space = Box(-np.inf, np.inf, (width,), np.float32)
    env.action_space = Box(-1e10, 1e10, (len(scale),), np.float32)
    total, index, level, history = 0, 0, 1, []
    if a.resume:
        meta = torch.load(
            a.resume.with_suffix(".pt"), map_location="cpu", weights_only=False
        )
        total, index, level, history = (
            meta["total"],
            meta["index"],
            meta["level"],
            meta["history"],
        )
        if meta["seed"] != a.seed or meta["worlds"] != n:
            raise ValueError("resume configuration")
        model = PPO.load(a.resume, device=a.backend)
        gen.set_state(meta["gen"])
        np.random.set_state(meta["numpy"])
        torch.set_rng_state(meta["rng"])
        if a.backend == "cuda":
            torch.cuda.set_rng_state(meta["cuda"])
        with np.load(out / "interface.npz") as z:
            for k, x in zip(
                ("basis", "weight", "bias", "scale"),
                (basis, weight, bias, scale),
                strict=True,
            ):
                np.testing.assert_allclose(x, z[k], atol=1e-8)
    else:
        np.savez(
            out / "interface.npz", basis=basis, weight=weight, bias=bias, scale=scale
        )
        model = PPO(
            "MlpPolicy",
            env,
            seed=a.seed,
            device=a.backend,
            n_steps=1024,
            batch_size=1024,
            n_epochs=5,
            learning_rate=0.00045,
            gamma=GAMMA**HOLD,
            gae_lambda=0.95,
            target_kl=0.018,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
        )
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
        model.save(out / "initial")
    model.set_logger(configure(folder=str(out), format_strings=[]))
    start = time.monotonic()
    base = total
    while True:
        jobs = schedule(n, level, a.seed, index)
        train = n if total < a.steps else 0
        print("sampling", index, total, LEVELS[level], flush=True)
        rows, episodes = collect(w, model, prior, jobs, train, gen)
        sample = rows[:train]
        tests = rows[n:]
        front = [r for r in sample if r["depth"] == LEVELS[level]]
        rate = sum(r["kind"] == "win" for r in front) / max(len(front), 1)
        log = {
            "index": index,
            "before": total,
            "stage": LEVELS[level],
            "tests": tests,
            "rate": rate,
            "retries": b.retry_count,
        }
        if train:
            # Count only accepted control windows included in the PPO update.
            frames = sum(
                (
                    r["decisions"] * HOLD
                    if r["kind"] == "solver"
                    else r["frames"] - int(r["kind"] == "range")
                )
                for r in sample
            )
            if frames <= 0:
                raise RuntimeError("no usable data")
            log["decisions"] = update(model, episodes, bulk=True)
            log["optimizer"] = int(
                next(iter(model.policy.optimizer.state.values()))["step"]
            )
            total += frames
            log["counts"] = {
                k: sum(r["kind"] == k for r in sample)
                for k in ("win", "timeout", "fall", "solver", "range")
            }
            log["attempted"] = sum(r["frames"] for r in sample)
            log["prefixes"] = sum(
                r["kind"] in ("range", "solver") and r["decisions"] > 0 for r in sample
            )
            log["peak"] = np.percentile(
                [r["peak"] for r in sample], [50, 95, 100]
            ).tolist()
            log["bottom"] = sum(r["bottom"] for r in sample)
            (out / f"batch-{index}.json").write_text(
                json.dumps(sample, allow_nan=False)
            )
            level, history = advance(level, history, rate)
            index += 1
            checkpoint = out / f"p{index:04}"
            model.save(checkpoint)
            torch.save(
                {
                    "total": total,
                    "index": index,
                    "level": level,
                    "history": history,
                    "worlds": n,
                    "seed": a.seed,
                    "gen": gen.get_state(),
                    "numpy": np.random.get_state(),
                    "rng": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if a.backend == "cuda" else None,
                },
                checkpoint.with_suffix(".pt"),
            )
            if log["before"] < 1000000 <= total or total >= a.steps:
                model = PPO.load(checkpoint, device=a.backend)
                model.set_logger(configure(folder=str(out), format_strings=[]))
        log.update(total=total, seconds=round(time.monotonic() - start, 2))
        with (out / "curve.jsonl").open("a") as f:
            print(json.dumps(log, allow_nan=False), file=f)
        print(
            index,
            total,
            round((total - base) / log["seconds"]),
            log.get("counts"),
            round(rate, 3),
            [r["peak"] for r in tests if not r["force"]][:4],
            [r["depth"] for r in tests if r["kind"] == "win" and not r["force"]],
            flush=True,
        )
        if not train:
            break
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "out", "geometry", "muscle", "factor"):
        p.add_argument(key, type=Path)
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--worlds", type=int, default=1536)
    p.add_argument("--steps", type=int, default=10000000)
    p.add_argument("--resume", type=Path)
    run(p.parse_args())
