"""Optional quadriceps cue for observed descent braking, never a control input."""

import numpy as np


class BrakingCredit:
    budget = 0.3

    def __init__(self, m, n):
        # Index actual activation states, which can differ from actuator IDs.
        self.ids = np.array(
            [
                [
                    m.actuator_actadr[m.actuator(f"{name}_{side}").id]
                    for name in ("recfem", "vasint", "vaslat", "vasmed")
                ]
                for side in "rl"
            ]
        )
        if (self.ids < 0).any() or np.unique(self.ids).size != 8:
            raise ValueError("Expected eight distinct quadriceps activation states")
        self.mean = np.zeros((n, 2))
        self.count = np.zeros(n, dtype=int)
        self.start, self.fastest, self.record = np.zeros((3, n))
        self.overshot = np.zeros(n, bool)

    def reset(self, i):
        self.mean[i] = self.count[i] = 0
        self.start[i] = self.fastest[i] = self.record[i] = 0
        self.overshot[i] = False

    def settle(self, terms, prev, cur, goal, peak, fail):
        # A leg must recruit more than its own past mean. This measure of
        # association cannot attribute net braking causally to a muscle.
        first = self.count == 0
        self.start[first] = prev["depth"][first]
        self.count += 1
        before = prev["act"][:, self.ids].mean(2)
        self.mean += (before - self.mean) / self.count[:, None]
        now = cur["act"][:, self.ids].mean(2)
        relative = np.maximum(now - self.mean, 0) / np.maximum(now, 1e-12)
        bilateral = relative.min(1)

        # Credit only new braking records. Depth progress since this reset
        # attenuates small oscillations even at a deep phase initialization.
        old = np.maximum(-prev["v"][:, 2], 0)
        down = np.maximum(-cur["v"][:, 2], 0)
        self.fastest = np.maximum(self.fastest, old)
        progress = np.clip((cur["depth"] - self.start) / goal, 0, 1)
        slowing = np.maximum(self.fastest - down, 0) / np.maximum(self.fastest, 1e-12)
        score = progress * slowing
        gain = np.maximum(score - self.record, 0)
        self.record = np.maximum(self.record, score)

        # Actual flexion relative to standing. Discount loading one knee
        # without enforcing an angle, target timing, or perfect symmetry.
        knees = np.maximum(cur["knee"], 0)
        paired = knees.min(1) / np.maximum(knees.mean(1), 1e-12)
        self.overshot |= np.maximum(peak, cur["depth"]) > goal + 15
        # Batch.fail includes contact, foot slip and balance at this step.
        valid = (
            (prev["v"][:, 2] < cur["v"][:, 2])
            & (cur["v"][:, 2] <= 0)
            & (cur["depth"] > prev["depth"])
            & (cur["depth"] > 0)
            & (cur["support"].min(1) > 0)
            & ~self.overshot
            & ~fail
        )
        terms["expert"] = self.budget * gain * bilateral * paired * valid
