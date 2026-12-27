"""Causal, bounded descent credit. No force or target pose is supplied to the actor."""

import numpy as np


class DescentCredit:
    def __init__(self, n):
        self.speed, self.bank, self.paid = np.zeros((3, n))
        self.overshot = np.zeros(n, bool)

    def reset(self, i):
        self.speed[i] = self.bank[i] = self.paid[i] = 0
        self.overshot[i] = False

    def settle(self, terms, prev, cur, goal, peak, fail):
        down = np.maximum(-cur["v"][:, 2], 0)
        self.speed = np.maximum(self.speed, down)
        self.overshot |= cur["depth"] > goal + 15
        # Retain some early directional feedback. Do not defer credit for ascent.
        lowering = cur["depth"] > prev["depth"]
        held = 0.75 * (
            terms["descent"] + lowering * (terms["tracking"] + terms["coordination"])
        )
        self.bank += held
        # Only braking actually observed in this episode can unlock credit.
        # Use the speed drop as a fraction of the observed maximum. Smoothly
        # suppress low-amplitude sensor noise, overshoots and horizontal drift.
        brake = (self.speed - down) / np.maximum(self.speed, 30.0)
        balance = 1 / (1 + (np.linalg.norm(cur["v"][:, :2], axis=1) / 150.0) ** 2)
        unlocked = self.bank * np.clip(peak / goal, 0, 1) * brake * balance
        release = np.maximum(unlocked - self.paid, 0) * (~fail & ~self.overshot)
        self.paid += release
        terms.update(withheld=-held, released=release)
