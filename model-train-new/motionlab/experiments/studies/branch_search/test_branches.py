"""Physical snapshot fidelity and isolation of verified branch targets."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.branches import (
    Fork,
    imitation,
    outcomes,
    winner,
)
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.network import Agent, N


class BranchTests(unittest.TestCase):
    def test_invalid_end_and_static_cannot_teach(self):
        f = SimpleNamespace(start={"goal": 100.0}, depth=50.0, speed=200.0)
        trial = np.zeros((32, 4, 6))
        trial[:, :, 0] = 1
        trial[:, :, 1] = np.linspace(51.0, 95.0, 32)[:, None]
        trial[:, 0, 2] = 200.0
        trial[18:, 1, 0] = 0
        trial[:, 2, 1] = 50.0
        trial[:, 3, 2] = np.linspace(180.0, 25.0, 32)
        results = outcomes(f, trial)
        self.assertEqual(winner(results), 3)
        self.assertIsNone(results[1]["score"])
        self.assertIsNone(results[1]["depth_320"])
        self.assertIsNone(winner(results[:3]))
        self.assertIsNone(winner([results[3], results[3]]))

    def test_imitation_does_not_train_distribution_scale(self):
        net = Agent(torch.eye(N, 31))
        x = torch.rand(8, 804)
        target = torch.rand(8, N)
        imitation(net, (x, target)).backward()
        self.assertIsNone(net.log_std.grad)
        self.assertGreater(net.action.weight.grad.norm(), 0)

    @torch.no_grad()
    def test_real_fork_keeps_solver_and_previous_command(self):
        path = Path(os.environ.get("MOTIONLAB_DATA", "runs/verified/web.npz"))
        if not path.is_file():
            self.skipTest("Requires the private Web export")
        raw = dict(np.load(path))
        m = model()
        row = np.flatnonzero(raw["reset"][:, 1] == 0)[0]
        src = Batch(m, raw, 17, initial_rows=[row])
        dest = Batch(m, raw, 91, n=2)
        fork = Fork(m)
        # Replay the exact 354-dimensional commands of a real standing prefix.
        rng = np.random.default_rng(42)
        for _ in range(70):
            u = np.clip(src.current["act"] + rng.normal(0, 0.002, (1, N)), 0, 1)
            _, done, *_ = src.step(u)
            if done.any():
                break
            fork.offer(src, src.obs())
            if np.isfinite(fork.distance):
                break
        self.assertTrue(np.isfinite(fork.distance))
        fork.restore(dest)
        for name in ("ctrl", "act", "qacc_warmstart", "qpos", "qvel"):
            np.testing.assert_array_equal(
                getattr(dest.ds[1], name), getattr(src.ds[0], name)
            )
        u = src.current["act"]
        a = src.integrate(u)
        b = dest.integrate(np.repeat(u, 2, axis=0))
        for i in range(2):
            np.testing.assert_array_equal(a[0], b[i])
            np.testing.assert_array_equal(src.ds[0].qvel, dest.ds[i].qvel)
            self.assertEqual(dest.ds[i].time, src.ds[0].time)
        self.assertEqual(dest.physical_steps, 10)
