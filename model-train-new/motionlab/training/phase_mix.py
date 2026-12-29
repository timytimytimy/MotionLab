"""Stratified episode starts with bounded hard-phase sampling. No task policy."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class PhaseMix:
    base: tuple = (0.20, 0.20, 0.25, 0.25, 0.10)
    difficulty: np.ndarray = field(default_factory=lambda: np.zeros(5))
    adaptive: bool = True

    def probabilities(self):
        prior = np.array(self.base, dtype=float)
        if (
            prior.shape != self.difficulty.shape
            or np.any(prior <= 0)
            or not np.isclose(prior.sum(), 1)
            or not np.isfinite(self.difficulty).all()
            or (self.difficulty < 0).any()
            or (self.difficulty > 1).any()
        ):
            raise ValueError("Invalid phase probabilities")
        if not self.adaptive or self.difficulty.sum() == 0:
            return prior
        # Half the starts retain the original mix. No phase is discarded.
        hard = prior * self.difficulty
        return 0.5 * (prior + hard / hard.sum())

    def draw(self, rng, size):
        if size < 1:
            raise ValueError("Expected at least one world")
        quantiles = (np.arange(size) + rng.random()) / size
        choices = np.searchsorted(self.probabilities().cumsum(), quantiles)
        return rng.permutation(choices)

    def observe(self, phases, errors):
        p = np.asarray(phases)
        e = np.asarray(errors)
        if (
            p.ndim != 1
            or p.shape != e.shape
            or p.dtype.kind not in "iu"
            or np.any((p < 0) | (p >= len(self.base)))
            or np.any((e < 0) | (e > 1))
            or not np.isfinite(e).all()
        ):
            raise ValueError("Expected one bounded outcome per training attempt")
        for i in np.unique(p):
            self.difficulty[i] = 0.75 * self.difficulty[i] + 0.25 * e[p == i].mean()

    def state(self):
        return dict(
            base=self.base, difficulty=self.difficulty.tolist(), adaptive=self.adaptive
        )

    @classmethod
    def restore(cls, obj):
        obj = cls(
            tuple(obj["base"]),
            np.array(obj["difficulty"], dtype=float),
            obj["adaptive"],
        )
        obj.probabilities()
        return obj
