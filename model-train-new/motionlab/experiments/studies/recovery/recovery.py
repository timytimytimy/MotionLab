"""Experiment 09. Allocate a fixed search budget across time, without policy updates."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.depth_search import (
    Descent,
    paired_search,
    rank,
)
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.exploration import pose_frame
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.tracking import save

STEPS, POPULATION, ROUNDS = 64, 16, 8
WINDOWS = {"single": (0,), "multi": (0, 12, 24, 36)}
LEVELS = (40, 60, 80)


def load(path, seed):
    raw = dict(np.load(path / "web.npz"))
    m = model()
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(path / "initial.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    walk = Descent(m, raw, seed)
    walk.scan(net)
    return m, raw, net, walk


def assess_path(root, states, delta_sq):
    # Each row is [live, depth, up speed, knee R/L, horizontal drift,
    # foot drift, horizontal speed, weakest foot load]. Never credit a reset.
    live = states[:, 0].astype(bool)
    n = int(np.logical_and.accumulate(live).sum())
    valid = states[:n]
    goal = root.start["goal"]
    peak = np.argmax(np.r_[root.depth, valid[:, 1]])
    bottom, knees = (
        (valid[peak - 1, 1], valid[peak - 1, 3:5])
        if peak
        else (root.depth, root.start_knee)
    )
    end = valid[-1, 1] if n else root.depth
    lift = min(goal, bottom) - max(0, end)
    extend = float(min(knees - valid[-1, 3:5])) if n else 0.0
    hit = goal <= bottom <= goal + 15
    finish = n == STEPS
    up = finish and valid[-1, 2] > 0 and end < valid[-11, 1]
    passed = finish and hit and lift >= 0.1 * goal and extend > 0 and up
    return {
        "valid_steps": n,
        "qualified": int(passed),
        "reached": int(finish and hit),
        "peak_mm": float(bottom),
        "rise_mm": float(lift),
        "end_mm": float(end),
        "min_extension": extend,
        "upward": int(up),
        "peak_step": int(peak),
        "up_mm_s": float(valid[-1, 2]) if n else None,
        "xy_mm": float(valid[-1, 5]) if n else None,
        "foot_mm": float(valid[-1, 6]) if n else None,
        "horizontal_mm_s": float(valid[-1, 7]) if n else None,
        "weak_foot_n": float(valid[-1, 8]) if n else None,
        "delta_sq": float(delta_sq[:n].sum()),
    }


def priority(r, goal):
    # Rank only within offline search. No reward or advantage enters PPO.
    progress = min(r["peak_mm"], goal) / goal
    overshoot = max(0.0, r["peak_mm"] - goal - 15) / goal
    drift = (r["xy_mm"] or 0.0) / 30
    return (
        r["valid_steps"],
        r["qualified"],
        r["reached"],
        progress - 2 * overshoot + r["rise_mm"] / goal - 0.2 * drift,
    )


class SearchBatch(Batch):
    def integrate(self, commands):
        loads = super().integrate(commands)
        self.weak = loads[:, :, :2].mean(1).min(1)
        return loads


@torch.no_grad()
def rollout(net, env, root, offsets):
    root.restore(env)
    live = np.ones(len(env.ds), bool)
    history, obs, act, change = [], [], [], []
    for offset in offsets:
        x = env.obs()
        mu = net(x)[0]
        u = (mu + offset).clip(0, 1)
        obs.append(x)
        act.append(u)
        change.append((u - mu.clip(0, 1)).square().sum(1).numpy())
        _, done, *_ = env.step(u.numpy())
        live &= ~done
        s = env.current
        history.append(
            np.column_stack(
                (
                    live,
                    s["depth"],
                    s["v"][:, 2],
                    s["knee"],
                    abs(s["xy"]).max(1),
                    np.linalg.norm(s["foot"], axis=2).max(1),
                    np.linalg.norm(s["v"][:, :2], axis=1),
                    env.weak,
                )
            )
        )
    states, delta = np.stack(history), np.stack(change)
    scores = [assess_path(root, states[:, i], delta[:, i]) for i in range(len(live))]
    return scores, states, torch.stack(obs), torch.stack(act)


def schedule(initial, shifts, windows):
    offsets = initial.new_zeros(STEPS, shifts.shape[0], initial.numel())
    offsets[:8] = initial
    for i, start in enumerate(windows):
        offsets[start : start + 8] += shifts[:, i]
    return offsets


@torch.no_grad()
def search(net, env, root, initial, rng_seed, arm, meta, folder, *, windows=None):
    if windows is None:
        windows = WINDOWS[arm]
    rng = torch.Generator().manual_seed(rng_seed)
    frame = torch.from_numpy(pose_frame(env.m, root.d, False))
    scale = net.sigmas()[1] / np.sqrt(len(windows))
    center = torch.zeros(len(windows), frame.shape[1])
    spread = torch.ones_like(center)
    results, best = [], None
    for gen in range(1, ROUNDS + 1):
        # Always draw all four blocks so paired innovations share block 0.
        noise = torch.randn(POPULATION // 2, 4, frame.shape[1], generator=rng)
        codes = center + spread * torch.cat((noise, -noise))[:, : len(windows)]
        shifts = scale * (codes @ frame.T)
        offsets = schedule(initial, shifts, windows)
        trials, states, obs, act = rollout(net, env, root, offsets)
        order = sorted(
            range(POPULATION),
            key=lambda i: priority(trials[i], meta["goal_mm"]),
            reverse=True,
        )
        for i, r in enumerate(trials):
            results.append(dict(**meta, arm=arm, generation=gen, candidate=i, **r))
        i = order[0]
        key = priority(trials[i], meta["goal_mm"])
        if best is None or key > best:
            best = key
            n = trials[i]["valid_steps"]
            np.savez_compressed(
                folder / f"{arm}.npz",
                obs=obs[:n, i].numpy(),
                u=act[:n, i].numpy(),
                offsets=offsets[:n, i].numpy(),
                states=states[:n, i],
                qualified=trials[i]["qualified"],
                generation=gen,
                candidate=i,
            )
        # A late window cannot have contributed to a transition that failed
        # before it began. Include ties, never adapt to padded observations.
        cutoff = priority(trials[order[3]], meta["goal_mm"])
        elite = [i for i in order if priority(trials[i], meta["goal_mm"]) >= cutoff]
        if len(elite) < POPULATION:
            for j, t in enumerate(windows):
                if cutoff[0] > t:
                    chosen = codes[elite, j]
                    center[j].lerp_(chosen.mean(0), 0.7)
                    spread[j].lerp_(chosen.std(0, correction=0), 0.7).clamp_(0.35, 1.5)
    return results


@torch.no_grad()
def run(path, out, seed, shard, count):
    m, raw, net, walk = load(path, seed)
    env = SearchBatch(m, raw, seed, n=POPULATION)
    common = SearchBatch(m, raw, seed, n=1)
    warm = Batch(m, raw, seed, n=9)
    roots = [(level, r) for level in LEVELS for r in walk.roots[level]]
    for level, root in roots[shard::count]:
        start = time.monotonic()
        goal = int(root.start["goal"])
        tag = f"{seed}_{goal}_{level}"
        folder = out / tag
        folder.mkdir(exist_ok=True, parents=True)
        rng_seed = seed * 1000000 + goal * 1000 + level
        meta = {
            "seed": seed,
            "goal_mm": goal,
            "level": level,
            "start_step": root.start["age"],
            "start_mm": root.depth,
            "down_mm_s": root.speed,
        }
        proposals = []
        list(
            paired_search(
                net, warm, root, rng_seed, proposals=proposals, modes=("cem",)
            )
        )
        short, initial = max(proposals, key=lambda item: rank(item[0]))
        controls = schedule(initial, torch.zeros(1, 1, m.nu), ())
        checks, states, _, act = rollout(net, common, root, controls)
        n = checks[0]["valid_steps"]
        assert min(n, 32) == short["valid_steps"]
        np.savez_compressed(
            folder / "common.npz",
            states=states[:n, 0],
            u=act[:n, 0].numpy(),
            initial=initial.numpy(),
        )
        save(folder / "common.csv", [dict(**meta, **checks[0])])
        print(tag, "common", n, "short turn", short["turn"], flush=True)
        rows = []
        for arm in WINDOWS:
            before = env.physical_steps
            group = search(net, env, root, initial, rng_seed + 10000, arm, meta, folder)
            assert env.physical_steps - before == 5 * STEPS * POPULATION * ROUNDS
            save(folder / f"{arm}.csv", group)
            rows.extend(group)
            print(
                tag,
                arm,
                max(r["valid_steps"] for r in group),
                sum(r["qualified"] for r in group),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        save(folder / "search.csv", rows)


@torch.no_grad()
def timing(path, out):
    """Replay the previously reported exact-depth reversal before testing rescue."""
    from motionlab.experiments.studies._shared.branches import winner

    seed, goal, level = 42, 60, 40
    m, raw, net, walk = load(path, seed)
    root = next(r for r in walk.roots[level] if r.start["goal"] == goal)
    key = seed * 1000000 + goal * 1000 + level
    proposals = []
    list(
        paired_search(
            net,
            Batch(m, raw, seed, n=9),
            root,
            key,
            proposals=proposals,
            modes=("cem",),
        )
    )
    second = proposals[9:18]
    prior, initial = second[winner([r[0] for r in second])]
    np.testing.assert_allclose(
        [prior["peak_mm"], prior["depth_320"]], [60.255888, 55.083765], atol=1e-4
    )
    folder = out / "timing"
    folder.mkdir(exist_ok=True, parents=True)
    meta = {
        "seed": seed,
        "goal_mm": goal,
        "level": level,
        "start_step": root.start["age"],
        "start_mm": root.depth,
        "down_mm_s": root.speed,
    }
    checks, states, _, act = rollout(
        net,
        SearchBatch(m, raw, seed, n=1),
        root,
        schedule(initial, torch.zeros(1, 1, m.nu), ()),
    )
    n = checks[0]["valid_steps"]
    assert n == 37
    np.savez_compressed(
        folder / "prior.npz",
        states=states[:n, 0],
        u=act[:n, 0].numpy(),
        initial=initial.numpy(),
    )
    save(folder / "prior.csv", [dict(**meta, **checks[0])])
    env = SearchBatch(m, raw, seed, n=POPULATION)
    for t in (8, 16, 24, 32):
        arm = f"after{10 * t}"
        rows = search(
            net, env, root, initial, key + 20000, arm, meta, folder, windows=(t,)
        )
        save(folder / f"{arm}.csv", rows)
        print(
            arm,
            max(r["valid_steps"] for r in rows),
            sum(r["qualified"] for r in rows),
            flush=True,
        )
    assert env.physical_steps == 4 * 5 * STEPS * POPULATION * ROUNDS


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    if not 0 <= args.shard < args.count:
        p.error("Invalid shard")
    torch.set_num_threads(1)
    if args.timing:
        if args.seed != 42:
            p.error("The previous exact-depth hit was seed 42")
        timing(args.source, args.out)
    else:
        run(args.source, args.out, args.seed, args.shard, args.count)
