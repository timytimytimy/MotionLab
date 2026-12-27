"""Experiment 08: sample first crossings under the unperturbed neural actor."""

import numpy as np
import torch

from branches import BranchLearning, Fork, eligible_roots
from environment import Batch

LEVELS = (20, 40, 60, 80, 100)
APPROACH = 100


class Descent:
    """One live standing rollout per training depth. Never reuse a reset tail."""

    def __init__(self, m, web, seed):
        pool = web["reset"]
        stand = np.flatnonzero(pool[:, 1] == 0)
        self.goals, ix = np.unique(pool[stand, 0], return_index=True)
        if len(self.goals) != 5 or not np.all(pool[stand, 5:] == pool[stand[0], 5:]):
            raise ValueError("Need the five training depths and shared standing state")
        self.rows = stand[ix]
        self.env = Batch(m, web, seed, initial_rows=self.rows)
        self.roots = {}
        self.coverage = []

    @torch.no_grad()
    def scan(self, net):
        env = self.env
        for i, row in enumerate(self.rows):
            env.reset(i, row)
        env.current = env.sense.read(env.ds)
        self.commands = []
        live = np.ones(len(self.goals), bool)
        self.roots = {level: [] for level in (8, *LEVELS)}
        self.coverage = []
        peaks = np.zeros(len(self.goals))
        have_first = np.zeros_like(live)
        for t in range(1, APPROACH + 1):
            cmd = net(env.obs())[0].clip(0, 1)
            self.commands.append(cmd.clone())
            _, done, *_ = env.step(cmd.numpy())
            live &= ~done
            s = env.current
            pct = s["depth"] / self.goals * 100
            drift = np.maximum(
                abs(s["xy"]).max(1), np.linalg.norm(s["foot"], axis=2).max(1)
            )
            early = live & ~have_first & eligible_roots(env)
            have_first |= early
            for level in self.roots:
                crossed = (
                    early if level == 8 else live & (peaks < level) & (pct >= level)
                )
                for i in np.flatnonzero(crossed):
                    usable = bool(
                        drift[i] < 20
                        and -s["v"][i, 2] > 30
                        and s["depth"][i] <= self.goals[i] + 15
                    )
                    self.coverage.append(
                        {
                            "level": level,
                            "goal": float(self.goals[i]),
                            "pct": float(pct[i]),
                            "ms": t * 10,
                            "down": float(-s["v"][i, 2]),
                            "lateral": float(drift[i]),
                            "usable": usable,
                        }
                    )
                    if usable:
                        root = Fork(env.m)
                        root.capture(env, env.obs(), i)
                        root.start_knee = s["knee"][i].copy()
                        root.distance = 0.0
                        self.roots[level].append(root)
            peaks = np.where(live, np.maximum(peaks, pct), peaks)
        return self.coverage


class DepthSearch(BranchLearning):
    """Refresh a depth-stratified bank every five updates from the current actor."""

    def __init__(self, m, web, seed, mode):
        super().__init__(m, web, seed)
        self.descent = Descent(m, web, seed)
        self.sampler = np.random.default_rng(seed + 1)
        self.mode = mode

    def prepare(self, net, update):
        block = (update - 1) % 5
        if block == 0:
            self.descent.scan(net)
            self.visits = {k: 0 for k in self.descent.roots}
            for roots in self.descent.roots.values():
                self.sampler.shuffle(roots)
            self.order = self.sampler.permutation(LEVELS)
        requested = 8 if self.mode == "first" else int(self.order[block])
        available = [
            k
            for k, v in self.descent.roots.items()
            if v and (k == 8) == (self.mode == "first")
        ]
        chosen = None
        if available:
            # Reallocate an unavailable level to the least sampled live stratum.
            chosen = (
                requested
                if requested in available
                else min(available, key=lambda k: (self.visits[k], -k))
            )
            pool = self.descent.roots[chosen]
            self.fork = pool[self.visits[chosen] % len(pool)]
            self.fork.distance = 0.0
            self.visits[chosen] += 1
        else:
            self.fork.distance = np.inf
        self.log = {"requested": requested, "level": chosen, "block_age": block}
        if block == 0:
            self.log["crossings"] = self.descent.coverage
        # 500 approach steps / 5 updates, 320 per search. Spend unused
        # branch budget on PPO if the unperturbed policy cannot descend.
        return 43 if chosen is not None else 59

    def check_update(self, net):
        return {**super().check_update(net), **self.log}

    @property
    def approach_steps(self):
        return self.descent.env.physical_steps // 5


def rank(trial):
    # Terminated proposals can direct further search by survival time, never
    # become training labels. Uphold the same 320 ms success criteria.
    return (
        trial["valid_steps"],
        int(trial["turn"]),
        int(trial["brake"]),
        trial["score"] if trial["score"] is not None else -np.inf,
    )


@torch.no_grad()
def paired_search(
    net, env, root, seed, captures=None, *, proposals=None, modes=("random", "cem")
):
    """Equal draw count, same initial signed muscle directions and random streams."""
    from branches import simulate, winner
    from exploration import pose_frame

    frame = torch.from_numpy(pose_frame(env.m, root.d, False))
    width = frame.shape[1]
    a, b = net.sigmas()
    for mode in modes:
        rng = torch.Generator().manual_seed(seed)
        center, spread = torch.zeros(width), torch.ones(width)
        for j in range(3):
            z = torch.randn(4, width, generator=rng)
            e = torch.randn(4, env.m.nu, generator=rng)
            # CEM optimizes only the 31 muscle synergy coefficients.
            codes = center + spread * torch.cat([z, -z])
            rest = e - (e @ frame) @ frame.T
            pulse = 1.5 * (b * codes @ frame.T + a * torch.cat([rest, -rest]))
            noise = torch.cat([torch.zeros(1, env.m.nu), pulse])
            history = [] if captures is not None else None
            trials, _, _ = simulate(net, env, root, noise, record=history)
            if proposals is not None:
                proposals.extend(
                    (item, offset.clone()) for item, offset in zip(trials, noise)
                )
            pick = winner(trials)
            if captures is not None and pick and trials[pick]["turn"]:
                captures[mode, j + 1] = (
                    torch.stack(history)[:, pick].clone(),
                    trials[pick],
                )
            draws = trials[1:]
            yield {
                "method": mode,
                "round": j + 1,
                "base_valid": trials[0]["valid_steps"],
                "base_brake": int(trials[0]["brake"]),
                "valid": sum(q["valid_steps"] == 32 for q in draws),
                "brakes": sum(q["brake"] for q in draws),
                "turns": sum(q["turn"] for q in draws),
                "better": int(pick is not None),
                "better_turn": int(pick is not None and trials[pick]["turn"]),
                "best_survival": max(q["valid_steps"] for q in draws),
            }
            if mode == "cem":
                # At an all-tied boundary no direction has earned preference.
                order = sorted(range(8), key=lambda i: rank(draws[i]), reverse=True)
                elite = [i for i in order if rank(draws[i]) >= rank(draws[order[1]])]
                if len(elite) < 8:
                    center = center.lerp(codes[elite].mean(0), 0.7)
                    spread = spread.lerp(codes[elite].std(0, correction=0), 0.7).clamp(
                        0.35, 1.5
                    )


def search_check(path, seed):
    from compare import save
    from network import Agent, synergy
    from physics import model

    raw = dict(np.load(path / "web.npz"))
    m = model()
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(path / "initial.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    approach = Descent(m, raw, seed)
    approach.scan(net)
    env = Batch(m, raw, seed, n=9)
    rows = []
    for level in LEVELS:
        for root in approach.roots[level]:
            goal = int(root.start["goal"])
            for result in paired_search(
                net, env, root, seed * 1000000 + goal * 1000 + level
            ):
                rows.append(
                    {
                        "seed": seed,
                        "goal_mm": goal,
                        "level": level,
                        "depth_mm": root.depth,
                        "down_mm_s": root.speed,
                        **result,
                    }
                )
    assert env.physical_steps == len(rows) * 9 * 32 * 5
    save(path / "search.csv", rows)
    print(seed, len(rows) // 6, "roots", env.physical_steps // 5, "branch steps")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    search_check(args.directory, args.seed)
