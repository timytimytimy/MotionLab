"""Exercise the deployed score on one native trajectory and artificial failure fixtures."""

from pathlib import Path
import argparse
import numpy as np
import torch

from motionlab.body.subjects import build
from motionlab.infra.native import NativeWorld
from motionlab.tasks.squat_progress import MotionScore, Progress, PERIOD


def check(path):
    m = build()
    with np.load(path, allow_pickle=False) as f:
        x = f["states"][0]
        controls = f["u"]
        states = f["states"]
    ref = MotionScore(m, path, "350-1-1-1", x)
    world = NativeWorld(m, 1, 1)
    world.start(x[None])
    names = [
        "reference",
        "still",
        "overshoot",
        "late slip",
        "fast loss",
        "repeated shallow",
        "half depth",
    ]
    count = len(names)
    p = Progress(count, ref)
    baseline = Progress(count)
    try:
        for i, u in enumerate(controls):
            s, h = world.step(torch.tensor(u[None]))
            np.testing.assert_array_equal(s.numpy()[0], states[i + 1])
            # Synthetic metrics are score fixtures, never physical episodes or PPO inputs.
            raw = h.repeat(count, 1)
            raw[1, 2] = 0
            raw[2, 2] *= 1.1
            if i == PERIOD - 1:
                raw[3, 2] = 30
            raw[4, 2] = i * 6
            if i == 40:
                raw[4, 8] = -0.01
            raw[5, 2] = min(i % 80, 80 - i % 80) * 2
            raw[6, 2] *= 0.5
            force = world.loads[:, :, :2].mean(1).repeat(count, axis=0)
            for tracker in (baseline, p):
                tracker.tick(
                    ~tracker.finished, s.numpy().repeat(count, axis=0), raw, force
                )
        for tracker in (baseline, p):
            assert tracker.hits.tolist() == [True] + [False] * (count - 1)
            scores = tracker.scores.sum(1)
            assert (
                scores.argmax() == 0
                and scores[1] == 0
                and scores[5] < 0.25
                and scores[4] < 0
            )
            print(dict(zip(names, scores.tolist(), strict=True)))
    finally:
        world.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    check(parser.parse_args().reference)
