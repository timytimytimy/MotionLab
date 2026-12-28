"""Training resets from states on live, uninterrupted standing rollouts."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from motionlab.body.physics import mj

STATE = mj.mjtState.mjSTATE_INTEGRATION
# Copy per-episode records only. Global statistics and exploration noise must
# never move from one lane to another. The reference row remains the original.
HISTORY = {
    "coach": (
        "fastest",
        "best_drop",
        "peak",
        "risen",
        "score",
        "debt",
        "slowest",
        "turned",
        "turn_pose",
        "measured_peak",
    ),
    "credit": (
        "mean",
        "count",
        "start",
        "fastest",
        "record",
        "overshot",
        "speed",
        "bank",
        "paid",
    ),
    "motion": ("direction", "record"),
}


@dataclass
class Visit:
    state: np.ndarray
    support: np.ndarray
    task: tuple
    history: dict


class VisitArchive:
    """Keep at most one encounter per band per standing episode.

    20 lanes with the original 4/4/5/5/2 split give 2/3/2/1 eligible branch
    lanes. Unavailable depths fall back to the already drawn Web reset.
    """

    def __init__(self, m, role, seed, *, min_future=0):
        if min_future < 0:
            raise ValueError("Negative confirmation window")
        self.min_future = min_future
        self.pending = defaultdict(deque)
        self.size = mj.mj_stateSize(m, STATE)
        self.rng = np.random.default_rng(seed)
        self.banks = defaultdict(lambda: deque(maxlen=32))
        self.standing = np.flatnonzero(role == 0)
        self.eligible = (role != 0) & (np.arange(len(role)) % 2 == 0)
        self.active = np.zeros(len(role), bool)
        self.support = np.zeros((len(role), 2))
        self.targets = np.full((len(role), 4), np.inf)
        self.counts = {
            k: np.zeros(5, dtype=int)
            for k in ("saved", "restored", "misses", "steps", "turns")
        }

    def stats(self):
        return {k: v.tolist() for k, v in self.counts.items()}

    def _admit(self, band, visit):
        self.banks[band, visit.task[0]].append(visit)
        self.counts["saved"][band] += 1

    def _confirm(self, i, age, done):
        waiting = self.pending[i]
        if done or age == 1:
            waiting.clear()
        while waiting and waiting[0][0] <= age:
            _, band, visit = waiting.popleft()
            self._admit(band, visit)

    def capture(self, env, cur, done, loads):
        """Call after settling rewards, before resetting any lane."""
        lanes = env.role[self.active]
        self.counts["steps"] += np.bincount(lanes, minlength=5)
        if env.coach is not None:
            turns = self.active & (env.coach.turn_age == env.age)
            self.counts["turns"] += np.bincount(env.role[turns], minlength=5)
        for i in self.standing:
            if self.min_future:
                self._confirm(i, env.age[i], done[i])
            if env.age[i] == 1:
                self.targets[i, :3] = self.rng.uniform(
                    [0.20, 0.40, 0.65], [0.40, 0.65, 0.95]
                )
                self.targets[i, 3] = 0.85
            if done[i] or env.pool[env.rows[i], 1] != 0:
                continue
            goal = env.goal[i]
            depth = cur["depth"][i] / goal
            vz = cur["v"][i, 2]
            if vz < 0 and 0.2 <= depth <= 1:
                band = 1 if depth < 0.4 else 2 if depth < 0.65 else 3
                if depth < self.targets[i, band - 1]:
                    continue
            elif (
                vz > 0
                and env.peak[i] / goal >= self.targets[i, 3]
                and env.peak[i] <= goal + 15
                and cur["depth"][i] < env.peak[i]
            ):
                band = 4
            else:
                continue
            self.targets[i, band - 1] = np.inf
            state = np.empty(self.size)
            mj.mj_getState(env.m, env.ds[i], state, STATE)
            task = (
                goal,
                env.rows[i],
                env.age[i],
                env.peak[i],
                env.rise[i],
                env.hold[i],
            )
            memory = {
                (key, name): getattr(getattr(env, key), name)[i].copy()
                for key, names in HISTORY.items()
                for name in names
                if hasattr(getattr(env, key), name)
            }
            visit = Visit(state, loads[i, :, :2].mean(0), task, memory)
            if self.min_future:
                self.pending[i].append((env.age[i] + self.min_future, band, visit))
            else:
                self._admit(band, visit)

    def restore(self, env, i):
        """At reset only, after drawing the ordinary goal and clearing history."""
        self.active[i] = False
        if not self.eligible[i]:
            return False
        band = env.role[i]
        bank = self.banks[band, env.goal[i]]
        if not bank:
            self.counts["misses"][band] += 1
            return False
        visit = bank[self.rng.integers(len(bank))]
        d = env.ds[i]
        mj.mj_resetData(env.m, d)
        mj.mj_setState(env.m, d, visit.state, STATE)
        mj.mj_forward(env.m, d)
        self.support[i] = visit.support
        (
            env.goal[i],
            env.rows[i],
            env.age[i],
            env.peak[i],
            env.rise[i],
            env.hold[i],
        ) = visit.task
        for (key, name), value in visit.history.items():
            getattr(getattr(env, key), name)[i] = value
        if env.coach is not None:
            # Preserve earned credit, never re-audit an earlier turn.
            env.coach.turn_age[i] = -1
        self.active[i] = True
        self.counts["restored"][band] += 1
        return True
