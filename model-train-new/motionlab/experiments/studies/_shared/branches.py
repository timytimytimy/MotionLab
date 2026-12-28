"""Experiment 07. Branch only from states reached under live standing rollouts."""

from collections import deque

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.data.web import HORIZONS
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.exploration import pose_frame


def eligible_roots(env):
    speed = -env.current["v"][:, 2]
    depth = env.current["depth"]
    # Avoid spending the entire branch budget on a state that already
    # touches a failure boundary. The termination test itself is unchanged.
    drift = np.abs(env.current["xy"]).max(1)
    slip = np.linalg.norm(env.current["foot"], axis=2).max(1)
    return (
        (np.maximum(drift, slip) < 20)
        & (env.pool[env.rows, 1] == 0)
        & (speed > 30)
        & (depth >= 0.08 * env.goal)
        & (depth < env.goal)
    )


class Fork:
    """Keep one actual descending state, including actuator/solver memory."""

    def __init__(self, m):
        self.d = mj.MjData(m)
        self.distance = np.inf

    def offer(self, env, x):
        speed = -env.current["v"][:, 2]
        depth = env.current["depth"]
        eligible = eligible_roots(env)
        # Near the time when braking could still change the outcome.
        distance = np.where(
            eligible, abs((env.goal - depth) / np.maximum(speed, 1) - 0.20), np.inf
        )
        i = distance.argmin()
        if distance[i] < self.distance:
            self.distance = distance[i]
            self.capture(env, x, i)

    def capture(self, env, x, i):
        speed = -env.current["v"][:, 2]
        depth = env.current["depth"]
        mj.mj_copyData(self.d, env.m, env.ds[i])
        self.x = x[i].clone()
        self.start = {
            k: getattr(env, k)[i].item()
            for k in ("goal", "age", "rows", "peak", "rise", "hold")
        }
        self.speed, self.depth = float(speed[i]), float(depth[i])

    def restore(self, env):
        # No training reward state is read by the branch scorer or policy.
        for d in env.ds:
            mj.mj_copyData(d, env.m, self.d)
        for k, v in self.start.items():
            getattr(env, k)[:] = v
        env.current = env.sense.read(env.ds)
        if not torch.equal(env.obs(), self.x.expand(len(env.ds), -1)):
            raise RuntimeError("Fork did not preserve observation")


def outcomes(fork, trial):
    """A reset never contributes a score or label. Compare at fixed horizons."""
    goal = fork.start["goal"]
    results = []
    for i in range(trial.shape[1]):
        observed = trial[:, i]
        ok = observed[:, 0] > 0
        info = {
            "valid_steps": int(ok.sum()),
            "score": None,
            "brake": False,
            "turn": False,
        }
        for h in HORIZONS:
            info[f"down_{h * 10}"] = float(observed[h - 1, 2]) if ok[h - 1] else None
            info[f"depth_{h * 10}"] = float(observed[h - 1, 1]) if ok[h - 1] else None
        if ok.all():
            depth, speed = observed[:, 1:3].T
            peak = int(depth.argmax())
            maximum = depth[peak]
            peak_knees = observed[peak, 3:5]
            # Experiment 08 includes the crossing itself. A correct reversal
            # at 100% must not need extra downward travel to be recognized.
            crossing = hasattr(fork, "start_knee")
            if crossing and fork.depth >= maximum:
                maximum, peak_knees = fork.depth, fork.start_knee
            speed0 = fork.speed if crossing else max(fork.speed, speed[7], speed[15])
            # Demand real deceleration while making progress. Uncontrolled
            # overshoots, stopping at the start and jumping back do not qualify.
            slowdown = (speed0 - max(speed[-1], 0)) / speed0
            progress = min(maximum, goal) / goal
            back = max(0, (min(maximum, goal) - max(depth[-1], 0)) / goal)
            turning = (
                progress >= 0.85
                and back >= 0.03
                and speed[-1] < 0
                and np.all(observed[-1, 3:5] < peak_knees)
            )
            if crossing:
                info["peak_mm"] = float(maximum)
                turning = turning and maximum <= goal + 15
            info["turn"] = bool(turning)
            info["brake"] = bool(
                (maximum > fork.depth + 0.02 * goal or (crossing and turning))
                and maximum <= goal + 15
                and slowdown >= 0.10
                and (depth[-1] >= fork.depth or turning)
            )
            if crossing and fork.depth >= goal:
                info["brake"] = bool(turning)
            # Score the whole 320 ms. Rank stable candidates by progress,
            # reducing descent speed, reversal, overshoot and lateral motion.
            info["score"] = float(
                progress
                + slowdown
                + turning
                + back
                - max(maximum - goal, 0) / goal
                - observed[:, 5].max() / 30
            )
        results.append(info)
    return results


def winner(results):
    base = results[0]["score"]
    eligible = [
        i
        for i, r in enumerate(results)
        if i
        and r["brake"]
        and r["score"] is not None
        and (base is None or r["score"] > base)
    ]
    return max(eligible, key=lambda i: results[i]["score"], default=None)


@torch.no_grad()
def simulate(net, env, fork, noise, *, record=None):
    """Follow the actor throughout. A paired offset lasts only the first 80 ms."""
    fork.restore(env)
    live = np.ones(len(env.ds), bool)
    trajectory, xlist, ulist = [], [], []
    for t in range(max(HORIZONS)):
        x = env.obs()
        mu = net(x)[0]
        if t < min(HORIZONS):
            mu = mu + noise
        u = mu.clip(0, 1)
        if t < min(HORIZONS):
            xlist.append(x)
            ulist.append(u)
        if record is not None:
            record.append(u.clone())
        _, done, *_ = env.step(u.numpy())
        live &= ~done
        s = env.current
        lateral = np.maximum(
            np.abs(s["xy"]).max(1), np.linalg.norm(s["foot"], axis=2).max(1)
        )
        trajectory.append(
            np.column_stack((live, s["depth"], -s["v"][:, 2], s["knee"], lateral))
        )
    return outcomes(fork, np.stack(trajectory)), torch.stack(xlist), torch.stack(ulist)


class BranchLearning:
    """Eight paired exploratory branches plus before/after no-noise controls."""

    def __init__(self, m, web, seed):
        self.fork = Fork(m)
        self.search = Batch(m, web, seed, n=9)
        self.post = Batch(m, web, seed, n=1)
        self.rng = torch.Generator().manual_seed(seed)
        self.bank = deque(maxlen=16)
        self.info = {}

    @property
    def steps(self):
        return (self.search.physical_steps + self.post.physical_steps) // 5

    @torch.no_grad()
    def search_once(self, net):
        f = self.fork
        self.info = {"forked": bool(np.isfinite(f.distance)), "selected": None}
        if not self.info["forked"]:
            return
        # Equal and opposite perturbations, both coactivation and reciprocal
        # directions. No joint targets, no use of the future Web trajectory.
        frames = torch.tensor(
            np.stack([pose_frame(self.search.m, f.d, c) for c in (False, True)])
        )
        noise = net.sample(
            torch.zeros(4, self.search.m.nu), self.rng, frames.repeat(2, 1, 1)
        )
        noise[2:] *= 2
        delta = torch.cat((torch.zeros_like(noise[:1]), noise, -noise))
        results, x, u = simulate(net, self.search, f, delta)
        best = winner(results)
        if best is not None:
            self.bank.append((x[:, best].clone(), u[:, best].clone()))
        self.info.update(
            start=f.start,
            initial_depth=f.depth,
            initial_down=f.speed,
            trials=results,
            selected=best,
        )

    def targets(self):
        if not self.bank:
            return None
        return tuple(torch.cat(v) for v in zip(*self.bank, strict=True))

    @torch.no_grad()
    def check_update(self, net):
        if self.info["forked"]:
            results, _, _ = simulate(
                net, self.post, self.fork, torch.zeros(1, self.post.m.nu)
            )
            self.info["post"] = results[0]
        self.fork.distance = np.inf
        self.info["bank_sequences"] = len(self.bank)
        return self.info


def imitation(net, targets):
    x, u = targets
    # Deterministic executed excitations. Fixed scale, no gradient to log_std.
    return ((net(x)[0].clip(0, 1) - u) / 0.01).square().mean()
