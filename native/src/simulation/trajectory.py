"""Adaptive samples of a vector-valued trajectory. No knowledge of joints or units."""
from collections import OrderedDict
from threading import Lock

import numpy as np
from scipy.interpolate import PchipInterpolator


class ClipCache:
    """Bounded, process-local LRU of completed clips only."""

    def __init__(self, limit=24):
        if limit < 1:
            raise ValueError("Invalid cache size")
        self.limit, self.items, self.lock = limit, OrderedDict(), Lock()

    def get(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]

    def put(self, key, value):
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.limit:
                self.items.popitem(last=False)


def _fill(samples, grid):
    """Split at every unavailable sample, including isolated failures."""
    data = np.full((len(grid), len(next(iter(samples.values())))), np.nan)
    block = []
    for i in [*sorted(samples), None]:
        if i is not None and np.isfinite(samples[i]).all():
            block.append(i)
            continue
        if len(block) == 1:
            data[grid == block[0]] = samples[block[0]]
        elif block:
            x = np.array(block)
            spline = PchipInterpolator(x, [samples[j] for j in block], axis=0)
            inside = (grid >= x[0]) & (grid <= x[-1])
            data[inside] = spline(grid[inside])
            for j in block:
                data[grid == j] = samples[j]
        block = []
    return data


def adaptive(steps, evaluate, atol, *, rtol=.02, stride=16, grid=None):
    """Yield progressively denser grids. evaluate(indices) returns vectors or None.

    Tolerances control the midpoint refinement test, not a bound on unseen data.
    steps+1 includes both endpoints. Pass motion-specific tolerances per channel.
    """
    atol = np.asarray(atol, dtype=float)
    if (steps < 1 or stride < 1 or steps % stride
            or stride & (stride-1) or not np.isfinite(rtol) or rtol < 0
            or atol.ndim != 1 or not atol.size or not np.isfinite(atol).all()
            or np.any(atol < 0)):
        raise ValueError("Invalid adaptive grid")
    grid = np.arange(steps+1) if grid is None else np.asarray(grid, float)
    if grid.ndim != 1 or not np.isfinite(grid).all() or np.any((grid<0)|(grid>steps)):
        raise ValueError("Invalid playback grid")
    samples = {}

    def add(indices):
        for i, row in zip(indices, evaluate(indices), strict=True):
            vector = np.full_like(atol, np.nan) if row is None else np.asarray(row, float)
            if vector.shape != atol.shape or (row is not None and not np.isfinite(vector).all()):
                raise ValueError("Invalid sample")
            samples[i] = vector

    base = list(range(0, steps+1, stride))
    add(base)
    spans = list(zip(base, base[1:])) if stride > 1 else []
    while spans:
        estimate = _fill(samples, np.arange(steps+1))
        midpoints = [(a+b)//2 for a, b in spans]
        add(midpoints)
        refine = []
        for (a, b), m in zip(spans, midpoints, strict=True):
            if m-a <= 1:
                continue
            actual = samples[m]
            if not (np.isfinite(estimate[m]).all() and np.isfinite(actual).all()):
                # Seek edges of gaps, but do not claim a solution in a failed span.
                split = any(np.isfinite(samples[i]).all() for i in (a, m, b))
            else:
                split = np.any(abs(actual-estimate[m]) > atol + rtol*abs(actual))
            if split:
                refine.extend(((a, m), (m, b)))
        spans = refine
        if spans:
            yield _fill(samples, grid), sorted(samples), False
    yield _fill(samples, grid), sorted(samples), True
