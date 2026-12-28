"""Training-only Web direction targets keyed by actual progress, without a clock."""

import numpy as np

from motionlab.data.web import DT, HORIZONS
from motionlab.experiments.studies._shared.environment import PoseReference


def _sample_branch(depth, angles, grid):
    """Interpolate on first passage, ignoring small reversals and standing holds."""
    records = np.maximum.accumulate(depth)
    fresh = np.r_[True, np.diff(records) > 0]
    return np.stack(
        [np.interp(grid, records[fresh], column[fresh]) for column in angles.T], axis=1
    )


def _paths(web):
    """Recover COM drop in mm from the training features written by data.kin."""
    clips = web["train_clips"]
    bins = int(clips[:, 1].max())
    grid = np.linspace(0, 1, bins + 1)
    paths = {}
    cursor = 0
    for (goal, duration, length), angles in zip(
        clips, web["train_angles"], strict=True
    ):
        n = int(length) - max(HORIZONS)
        # kin ends in [COM x,y,z in metres * 5, goal / 200, peak / 200, rise].
        x = web["train_x"][cursor : cursor + n]
        cursor += n
        if n <= duration or len(x) != n or not np.allclose(x[:, -3] * 200, goal):
            raise ValueError("Expected complete, ordered Web training inputs")
        drop = -200.0 * x[: duration + 1, -4].astype(float)
        bottom = int(drop.argmax())
        if not 0 < bottom < duration or abs(drop[bottom] - goal) > 2:
            raise ValueError("Invalid Web depth profile")
        drop /= drop[bottom]
        down = _sample_branch(drop[: bottom + 1], angles[: bottom + 1], grid)
        up = _sample_branch(1 - drop[bottom:], angles[bottom : duration + 1], grid)
        paths.setdefault(goal, []).append([down, up])
    if cursor != len(web["train_x"]):
        raise ValueError("Unexpected trailing Web training frames")
    goals = np.unique(clips[:, 0])
    return np.stack([np.median(paths[g], axis=0) for g in goals])


class ProgressReference(PoseReference):
    """Only for sign and coordination rewards. Never used by the policy."""

    def __init__(self, m, web, n):
        super().__init__(m, web)
        self.paths = _paths(web)
        self.group = np.searchsorted(np.unique(self.clips[:, 0]), web["reset"][:, 0])
        self.bins = self.paths.shape[2] - 1
        self.age = np.empty(n, dtype=int)

    def prepare(self, rows, age, prev, cur, goal, peak, rise):
        """Use peak and rise from BEFORE this step, including restored branch history."""
        depth = cur["depth"]
        fraction = np.minimum(peak / goal, 1.0)
        # Same eligibility for recovery as Coach.lift. The action must actually
        # move upwards, so retreating or swaying at a shallow depth earns nothing.
        up = (fraction >= 0.85) & (depth < prev["depth"])
        before = np.where(up, rise, fraction)
        now = np.where(up, fraction - np.maximum(depth, 0) / goal, depth / goal)
        # Each bin crossing can earn the direction score once. The Web grid
        # resolution comes from the longest clip, not the selected tempo.
        i, j = (np.clip(np.stack((before, now)), 0, 1) * self.bins).astype(int)
        # Stop the descent cue if another short prediction horizon at the
        # measured speed would pass the goal. No extension cue until ascent.
        down_speed = np.maximum(-cur["v"][:, 2], 0)
        braking = depth + down_speed * DT * min(HORIZONS) >= goal
        self.active = (j > i) & (up | (~braking & (depth > prev["depth"])))
        key = self.group[rows], up.astype(int)
        self.before = self.paths[key[0], key[1], i]
        self.after = self.paths[key[0], key[1], np.where(self.active, j, i)]
        self.age[:] = age

    def at(self, rows, age):
        """Both consumers query the same prepared batch at age or age - 1."""
        if np.array_equal(age, self.age):
            return self.after, self.active
        if np.array_equal(age, self.age - 1):
            return self.before, self.active
        raise ValueError("Prepare the current physical transition before scoring")
