"""Sample frozen search initialization under matched policy noise, without PPO updates."""

import argparse
from pathlib import Path

import dip_train
import numpy as np
from dip_evaluate import RecoveryPulse

CASES = (
    (0, 700),
    (-20, 700),
    (20, 700),
    (-20, 850),
    (20, 850),
    (-20, 140),
    (20, 140),
    (-20, 450),
    (20, 450),
    (-20, 260),
    (20, 260),
    (-20, 340),
    (20, 340),
)


def weights(src):
    with np.load(src / "decoder.npz") as z:
        if str(z["observation_layout"]) != "balance-v1":
            raise ValueError("CPU152 input directory required")
    m = np.zeros((4, 11), np.float32)
    m[:, :2] = np.load(src / "actor.npy")
    return m, np.zeros(4, np.float32), np.full(4, np.exp(np.float32(-5)), np.float32)


def collect(src, out, ms, seed, index):
    force, time = CASES[index]
    if time in {t for _, t in dip_train.TEST}:
        raise ValueError("evaluation leak")
    out.mkdir(parents=True, exist_ok=True)
    head = weights(src)
    dip_train.setup(src / "decoder.npz", ms)
    try:
        path = out / f"p{ms}-{seed}-{index}.npz"
        row, _ = dip_train.collect(
            ((force, time), seed, head, path, True), pulse_factory=RecoveryPulse
        )
        print(path.name, row, flush=True)
    finally:
        dip_train.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ms", type=float, choices=(0.5, 0.25), default=0.5)
    p.add_argument("--case", type=int, choices=range(len(CASES)), required=True)
    a = p.parse_args()
    collect(a.src, a.out, a.ms, a.seed, a.case)
