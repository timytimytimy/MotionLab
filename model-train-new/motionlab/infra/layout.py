"""Deterministic assignment of bodies to slots, independent of the movement."""

import math

import numpy as np


def layout(plan, pairs):
    """Return fixed model IDs for Warp and a cyclic set of within-body widths.

    Rotate stances within each physique when there are fewer pairs than
    distinct starts. A full-size batch repeats only complete subject sets.
    """
    sizes = np.array([len(ww) for _, ww in plan], dtype=int)
    if pairs < len(plan) or min(sizes) < 1:
        raise ValueError("Need at least one pair per physical subject")
    if pairs >= sizes.sum():
        if pairs % sizes.sum():
            raise ValueError("Use whole repeats of a balanced cohort")
        row = np.arange(sizes.sum())
        return np.repeat(np.arange(len(plan)), sizes).tolist() * (pairs // len(row)), [
            np.tile(row, pairs // len(row))
        ]
    ideal = pairs * sizes / sizes.sum()
    counts = np.maximum(1, np.floor(ideal).astype(int))
    while counts.sum() < pairs:
        counts[np.argmax(ideal - counts)] += 1
    while counts.sum() > pairs:
        counts[np.argmax(np.where(counts > 1, counts - ideal, -np.inf))] -= 1
    ids = np.repeat(np.arange(len(plan)), counts).tolist()
    rows = []
    for j in range(
        math.lcm(
            *(int(n // math.gcd(n, k)) for n, k in zip(sizes, counts, strict=True))
        )
    ):
        rows.append(
            np.concatenate(
                [
                    (np.arange(k) + j * k) % n + start
                    for n, k, start in zip(
                        sizes, counts, sizes.cumsum() - sizes, strict=True
                    )
                ]
            )
        )
    return ids, rows


def assigned_layout(plan, pairs, indices):
    """Resolve one explicit pair schedule. A reset determines its physical model."""
    row = np.asarray(indices)
    owners = np.repeat(np.arange(len(plan)), [len(ww) for _, ww in plan])
    if (
        row.shape != (pairs,)
        or row.dtype.kind not in "iu"
        or pairs < 1
        or np.any(row < 0)
        or np.any(row >= len(owners))
    ):
        raise ValueError("One valid start index per pair is required")
    return owners[row].tolist(), [row.astype(np.int64, copy=True)]


def tiled_layout(plan, pairs, tile_pairs):
    """Combine consecutive physical cohorts without losing partial stance sets."""
    if tile_pairs is None:
        return layout(plan, pairs)
    if tile_pairs <= 0 or pairs < tile_pairs or pairs % tile_pairs:
        raise ValueError("Parallel pairs must be whole repeats of the base tile")
    ids, rows = layout(plan, tile_pairs)
    n = pairs // tile_pairs
    return ids * n, [
        np.concatenate([rows[(i + j) % len(rows)] for j in range(n)])
        for i in range(0, math.lcm(n, len(rows)), n)
    ]
