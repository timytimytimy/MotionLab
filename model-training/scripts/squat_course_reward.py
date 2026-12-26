"""Task shaping and promotion based on complete, unassisted physical episodes."""

import math
from dataclasses import dataclass

LEVELS = (0.0, 0.04, 0.08, 0.12, 0.20, 0.321)


@dataclass
class Curriculum:
    level: int = 0
    streak: int = 0

    @property
    def depth(self):
        return LEVELS[self.level]

    def observe(self, episodes):
        # All stances must pass two consecutive deterministic evaluation rounds.
        if not episodes or any(not e["certified"] for e in episodes):
            self.streak = 0
            return
        approved = all(e["success"] if self.depth else e["standing"] for e in episodes)
        self.streak = self.streak + 1 if approved else 0
        if self.streak >= 2 and self.level < len(LEVELS) - 1:
            self.level += 1
            self.streak = 0


@dataclass
class Progress:
    best: float = 0.0
    back: float = 0.0
    braked: float = 0.0

    def reward(self, info, goal, depth, speed, bottom):
        if not info["valid_transition"]:
            raise ValueError("unverified physics")
        if info["reason"] == "fall":
            return -5.0
        terms = info["terms"]
        quality = sum(
            terms[k] for k in ("balance", "feet", "torso", "smooth", "effort")
        )
        if not goal:
            return quality + terms["height"]
        frac = min(1.0, max(0.0, depth / goal))
        gain = 0.0
        if terms["feet"] > 0:
            # One-time improvements. Repeating the same excursion earns no extra progress.
            if not bottom or self.best < 1.0:
                controlled = frac * math.exp(-(speed**2))
                gain += 2 * max(0.0, controlled - self.best)
                self.best = max(self.best, controlled)
            brake = frac * math.exp(-((speed / 0.2) ** 2))
            gain += max(0.0, brake - self.braked)
            self.braked = max(self.braked, brake)
            if bottom:
                back = (1 - frac) * math.exp(-(speed**2))
                gain += 4 * max(0.0, back - self.back)
                self.back = max(self.back, back)
        return quality + gain + 8.0 * info["success"]
