"""Batch many candidate control prefixes from the same native states."""

import numpy as np
import torch
from .forks import Forks, Kinematics, cuda_world


class CandidateBatch:
    """One independent simulated lane per (proposal, instance), seeded only in scratch."""

    def __init__(self, models, starts, qi, vi, count, device, *, concurrent=False):
        if not models or len(starts) != len(models) or count < 1:
            raise ValueError("Invalid batch")
        self.n = len(models)
        self.count = count
        self.world = cuda_world(
            list(models) * count,
            np.tile(starts, (count, 1)),
            device,
            concurrent=concurrent,
        )
        self.forks = Forks(self.world)
        self.read = Kinematics(self.world, qi, vi)
        self.dtype = self.world.dtype
        self.device = self.world.device

    @torch.no_grad()
    def evaluate(self, lanes, controls, ticks):
        """Return [candidates,bodies,horizon,...] and per-tick legality inputs."""
        shape = (len(ticks), self.count, self.n, self.world.ctrl.shape[1])
        if len(lanes) != self.n or controls.shape != shape:
            raise ValueError("Wrong body, horizon or actuator count")
        # Pack each physical state once, sharing it only as a read-only origin.
        packed = np.column_stack(
            [
                np.stack([getattr(d, k) for d in lanes])
                for k in ("qpos", "qvel", "act", "time", "qacc", "qacc_warmstart")
            ]
        )
        data = torch.as_tensor(packed, device=self.device, dtype=self.dtype)
        self.forks.seed(data.repeat(self.count, 1))
        tape = torch.as_tensor(controls, device=self.device, dtype=self.dtype).flatten(
            1, 2
        )
        state, signals = self.forks.evaluate(tape, ticks, self.read)
        return tuple(x.unflatten(0, (self.count, self.n)) for x in (state, signals))

    def close(self):
        self.world.close()
