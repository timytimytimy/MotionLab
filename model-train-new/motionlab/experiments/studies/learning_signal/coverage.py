"""Ablate the reach of skill protection at the same 32 target pairs per update."""

from contextlib import contextmanager

import numpy as np
import torch

from motionlab.body.anatomy import key
from motionlab.data.cohort import labels, training
from motionlab.experiments.runtime import worlds

from .protocol import TARGET


def roster(meta, kept):
    original = training(meta["conditions"], 256)
    selected = [
        (s, [w for w in widths if key(w, s) in kept or key(w, s) == TARGET])
        for s, widths in original
    ]
    selected = [(s, ww) for s, ww in selected if ww]
    if len(kept) != 94 or set(labels(selected)) != (set(kept) | {TARGET}):
        raise ValueError("Need all 94 inherited skills and one new target")
    return original, selected


def assignments(all_ids, kept):
    # Same random stream positions as the original target in the eight-stance study.
    lanes = np.arange(256)
    old = [i for i, k in enumerate(all_ids) if k in kept]
    if len(old) != 94 or TARGET in kept:
        raise ValueError("Wrong protective cohort")
    ordered = np.random.default_rng(561).permutation(old)
    row = np.full(256, all_ids.index(TARGET), dtype=np.int64)
    row[lanes % 8 != 0] = np.resize(ordered, 224)
    return row


@contextmanager
def prepared(meta, kept, layout, settings, coverage):
    if not coverage:
        with worlds(*layout, **settings) as shared:
            yield shared
        return
    original, selected = roster(meta, kept)
    if layout[0] != selected or layout[-1] != 256:
        raise ValueError("Invalid budget/roster")
    ids = labels(original)
    row = assignments(ids, kept)
    # Cache keys bind a complete body and its canonical set of widths. Reuse those
    # physical starts. Discard unselected rows before handing anything to PPO.
    with worlds(original, *layout[1:], pair_indices=row, **settings) as (
        env,
        x,
        c,
        idx,
    ):
        take = torch.tensor([ids.index(k) for k in labels(selected)], device=idx.device)
        invert = idx.new_full((len(ids),), -1)
        invert[take] = torch.arange(len(take), device=idx.device)
        mapped = invert[idx]
        if (mapped < 0).any() or not torch.equal(take[mapped], idx):
            raise ValueError("Mismatched physical lanes")
        yield env, x[take], c[take], mapped
