"""Optional training-only additions to the direction reward. All angles in radians."""

import numpy as np


def _imbalance(s):
    # Bounded potential. Increasing imbalance is charged first, then partially refunded.
    offset = np.abs(s["xy"]).max(1) / 30
    drift = np.linalg.norm(s["v"][:, :2], axis=1) / 150
    return np.minimum(1, (offset + drift) / 2)


class Coach:
    def __init__(self, level, n, *, anticipate=False):
        if level not in ("B", "C", "D"):
            raise ValueError(level)
        self.level = level
        self.reset_roles = None
        self.anticipate = anticipate
        self.fastest = np.zeros(n)
        self.best_drop = np.zeros(n)
        self.peak, self.risen, self.score = np.zeros((3, n))
        self.debt = np.zeros(n)
        self.slowest = np.full(n, np.inf)
        self.turned = np.zeros(n, bool)
        # Cumulative diagnostics only. Follow the same episode through PPO updates.
        self.turn_age = np.full(n, -1)
        self.turn_pose = np.zeros((n, 3))
        self.audit = {
            key: np.zeros(5, dtype=int)
            for key in ("turns", "early_end", "observed_200", "continued_200")
        }
        self.count = np.zeros(5)
        self.credit = np.zeros(5)
        self.slots = np.array([4, 4, 5, 5, 2])

    def reset(self, i):
        self.peak[i] = self.risen[i] = self.score[i] = 0
        self.debt[i] = 0
        self.slowest[i] = np.inf
        self.fastest[i] = self.best_drop[i] = 0
        self.turned[i] = False
        self.turn_age[i] = -1

    def _anticipatory_brake(self, prev, cur, goal, fail):
        """Bounded velocity-drop records with a pre-action urgency weight."""
        old = np.maximum(-prev["v"][:, 2], 0.0)
        new = np.maximum(-cur["v"][:, 2], 0.0)
        # Time to target at current downward speed, and constant deceleration
        # to stop there. Ratio forms avoid division by zero at rest or at goal.
        dist = np.maximum(goal - prev["depth"], 0.0)
        time_risk = 0.2 * old / np.maximum(0.2 * old + dist, 1e-12)
        accel_risk = old**2 / np.maximum(old**2 + 2 * dist * 1500.0, 1e-12)
        urgency = (time_risk + accel_risk) / 2
        # Smooth speed normalization preserves differences above 300 mm/s.
        # Only improve the episode's best reduction from a previous peak.
        self.fastest = np.maximum(self.fastest, old / (old + 300))
        drop = self.fastest - new / (new + 300)
        gain = np.maximum(drop - self.best_drop, 0)
        self.best_drop = np.maximum(self.best_drop, drop)
        eligible = (
            (old > new)
            & (prev["depth"] >= 0)
            & (cur["depth"] <= goal + 15)
            & ~self.turned
            & ~fail
        )
        return 0.6 * gain * urgency * eligible

    def step(self, prev, cur, goal, age, rows, ref, fail, done, completed):
        target, active = ref.at(rows, age)
        before, _ = ref.at(rows, age - 1)
        # Bilateral hip, knee and ankle, in that order. All three ipsilateral
        # pairs count separately. Matching two directions earns partial credit.
        cols = [0, 1, 2, 3, 8, 9]
        ids = ref.ids[cols]
        move = cur["q"][:, ids] - prev["q"][:, ids]
        want = (target - before)[:, cols]
        hits = (move * want > 0) & (np.abs(want) > 1e-10)
        count = hits.reshape(-1, 3, 2).sum(axis=1)
        sync = (count * (count - 1)).sum(1) / 12
        terms = {"coordination": 0.012 * sync * (active & ~fail)}
        if self.level == "B":
            return terms

        # Each speed record is credited once, independently of depth records.
        depth = cur["depth"]
        if self.anticipate:
            terms["deceleration"] = self._anticipatory_brake(prev, cur, goal, fail)
        else:
            zone = (depth >= 0.70 * goal) & (depth <= goal + 15) & ~self.turned
            old = np.clip(-prev["v"][:, 2], 0, 300)
            new = np.clip(-cur["v"][:, 2], 0, 300)
            prior = np.minimum(self.slowest, old)
            decel = np.where(zone, np.maximum(0, prior - new), 0)
            self.slowest = np.where(zone, np.minimum(prior, new), self.slowest)
            terms["deceleration"] = 0.6 * decel / 300 * ~fail

        # Overshooting below the target and bouncing back to it earns nothing.
        self.peak = np.minimum(
            goal, np.maximum.reduce([self.peak, prev["depth"], depth])
        )
        height = (self.peak - np.maximum(depth, 0)) / goal
        fresh = np.maximum(height - self.risen, 0)
        up = (self.peak >= 0.85 * goal) & (cur["v"][:, 2] > 0) & ~fail
        extending = (move[:, :4] < 0).mean(1)
        terms["lift"] = 1.2 * fresh * up * (0.5 + 0.5 * extending)
        turn = (
            up
            & ~self.turned
            & (fresh > 0)
            & (height >= 0.03)
            & (move[:, 2:4] < 0).all(1)
        )
        terms["turn"] = 0.35 * turn
        self.turned |= turn
        self.turn_age[turn] = age[turn]
        elapsed = age - self.turn_age
        watching = self.turned & (self.turn_age >= 0)
        check = watching & (elapsed == 20)
        interrupted = watching & ((done & (elapsed < 20)) | (fail & check))
        observed = check & ~fail
        knees = cur["q"][:, ids[2:4]]
        self.turn_pose[turn, 0] = depth[turn]
        self.turn_pose[turn, 1:] = knees[turn]
        continued = (
            observed
            & (depth < self.turn_pose[:, 0])
            & (knees < self.turn_pose[:, 1:]).all(1)
        )
        roles = ref.phase[rows] if self.reset_roles is None else self.reset_roles
        for key, mask in (
            ("turns", turn),
            ("early_end", interrupted),
            ("observed_200", observed),
            ("continued_200", continued),
        ):
            if mask.any():
                self.audit[key] += np.bincount(roles[mask], minlength=5)
        self.risen = np.maximum(self.risen, height)
        if self.level == "D":
            diff = _imbalance(prev) - _imbalance(cur)
            refund = np.minimum(self.debt, np.maximum(diff, 0))
            charge = np.maximum(-diff, 0)
            self.debt += charge - refund
            terms["correction"] = 0.5 * (0.8 * refund * ~fail - charge)
            # One observation per reset at the same 200 ms horizon. Early
            # failures score zero. A reassignment affects future resets only.
            self.score += sync * active
            use = (age == 20) | (done & (age < 20))
            if use.any():
                phase = ref.phase[rows[use]]
                value = np.where(completed, 1, self.score / 20 * ~fail)
                self.count += np.bincount(phase, minlength=5)
                self.credit += np.bincount(phase, weights=value[use], minlength=5)
        return terms

    def roles(self):
        """Transfer at most one of 20 slots per measured curriculum adjustment."""
        if self.level != "D" or self.score.size != 20 or self.count.min() < 5:
            return None
        rate = self.credit / self.count
        self.credit[:] = self.count[:] = 0
        gap = rate[:, None] - rate[None, :]
        gap[self.slots <= [4, 2, 2, 2, 2], :] = -1
        gap[:, self.slots >= 6] = -1
        if gap.max() < 0.08:
            return None
        source, dest = np.unravel_index(gap.argmax(), gap.shape)
        self.slots[source] -= 1
        self.slots[dest] += 1
        return np.repeat(np.arange(5), self.slots)
