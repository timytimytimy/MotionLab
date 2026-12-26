"""Frozen failure coverage on training conditions. No update and no held-out pulses."""

import sys
from pathlib import Path

import numpy as np
from bridge_pair import write
from dip_train import TEST, collect, setup, timeout_actor

# First training strengths, train-only onset. Same disturbance either way.
CASES = ((0, 450), (-3, 450), (-6, 450), (6, 450))


def run(src, out, index):
    load = CASES[index]
    if load in TEST:
        raise ValueError("reserved evaluation case")
    out.mkdir(exist_ok=True, parents=True)
    with np.load(src / "cross" / "decoder.npz") as z:
        prior = dict(z)
    actor = timeout_actor(prior)
    W = np.zeros((4, 9), dtype=np.float32)
    W[:, :2] = actor
    weights = (W, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
    setup(src / "cross" / "decoder.npz", 0.5)
    path = out / f"case{index}.npz"
    row, _batch = collect((load, 7, weights, path, False))
    with np.load(path) as z:
        x = z["metrics"]
        states = z["states"]
        actions = z["actions"]
        np.testing.assert_array_equal(phase_actions(actor, states), actions)
    n = len(x) - int(not row["valid"])
    rec = dict(
        row,
        valid_windows=n,
        trace=np.round(x[:n], 10).tolist(),
        columns=["drop_mm", "dx_mm", "vx_mm_s", "lock"],
    )
    print(row, flush=True)
    write(out / f"pulse{index}.json", rec)


def phase_actions(actor, states):
    return actor.T[states[:-1, 1].astype(int)]


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
