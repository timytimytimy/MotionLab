"""Independent physical continuation batches. No task, policy or action selector."""

import numpy as np
import torch

from .native_batch import NativeBatch
from .forks import Forks


def snapshots(models, lanes, commands, intervals, workers):
    """Record the full Euler state before each command, including solver history."""
    if (
        len(intervals) != len(commands)
        or len(models) != len(lanes)
        or not lanes
        or min(intervals) < 1
    ):
        raise ValueError("Invalid native transition schedule")
    history = []
    engine = NativeBatch(models[0], lanes, workers, models=models)
    try:
        for duration, control in zip(intervals, commands, strict=True):
            history.append(
                np.column_stack(
                    [
                        np.stack([getattr(d, k) for d in lanes])
                        for k in (
                            "qpos",
                            "qvel",
                            "act",
                            "time",
                            "qacc",
                            "qacc_warmstart",
                        )
                    ]
                )
            )
            for _ in range(int(duration)):
                engine.integrate(control)
    finally:
        engine.close()
    return np.stack(history)


def pack(fields):
    return torch.cat([f.reshape(len(f), -1) for f in fields], 1)


class PairedContinuations:
    """Run unperturbed, proposed, and matched-action branches in one device graph.

    Each row of the leading batch has a distinct reference. The second and
    third blocks contain replicas in the same order with equal start states.
    Histories of those independent branches never enter an evaluation.
    """

    def __init__(self, world, n, replicas):
        if min(n, replicas) < 1 or n * (1 + 2 * replicas) != world.lanes:
            raise ValueError("World size incompatible with paired layout")
        self.n = n
        self.k = n * replicas
        self.subjects = torch.arange(n, device=world.device).repeat(replicas)
        self.forks = Forks(world)
        self.world = world

    def branch(self, reference, departed, nominal, sample, steps):
        if steps < 1 or len(reference) != self.n or len(departed) != self.k:
            raise ValueError("Invalid paired requests")
        seed = torch.cat([reference, departed, departed])
        self.forks.seed(seed)
        self.forks.restore()
        tape = torch.cat([nominal, sample, nominal[self.subjects]])
        measures = []
        for _ in range(int(steps)):
            _, signals = self.world.step(tape)
            measures.append(signals)
        end = pack(self.forks.fields)
        return end.split([self.n, self.k, self.k]), torch.stack(measures, 1).split(
            [self.n, self.k, self.k]
        )
