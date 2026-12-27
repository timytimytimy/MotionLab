import unittest
from collections import Counter

import torch
from dip_dynamics import HEIGHT, WIDTH, N, projected_step
from dip_schur import ShoulderUpdate


class ShoulderSystem(unittest.TestCase):
    def setUp(self):
        d = self.d = torch.zeros((3, HEIGHT, WIDTH), dtype=torch.double)
        gen = torch.Generator().manual_seed(313)
        M = torch.randn(3, N, N, generator=gen, dtype=d.dtype) * 0.04
        d[:, :N, :N] = M @ M.mT + torch.eye(N)
        d[:, 0, N] = -1
        d[:, -5, 1] = 1
        d[:, -4, 2] = 1
        self.h = 0.0005
        d[:, -3:-1, :N] = self.h**2 * d[:, -5:-3, :N]
        d[:, -3:-1, N] = d.new_tensor(
            [[0.0001, 0.0002], [0.0001, -0.0002], [-0.0001, -0.0002]]
        )
        j = d.new_zeros(3, 4, N)
        j[:, 0, 0] = 1
        j[:, 1, 0] = -1
        rhs = d.new_full((3, 4), -10.0)
        rhs[:, 0] = 0
        self.planes = j, rhs
        self.local = ShoulderUpdate(Counter(), d.new_ones(3, N))
        self.full(self.local)

    def full(self, local=None):
        return projected_step(
            self.d,
            None,
            None,
            None,
            10,
            unilateral=(*self.planes, self.h, None),
            shoulder=local,
        )

    def test_two_one_and_zero_pressures_and_hinge(self):
        for angle in (0.02, 0.03, 0.09):
            self.d[:, -5, 3] = angle
            self.d[:, -3, 3] = angle * self.h**2
            out = self.local.attempt(self.d, self.planes, self.h)
            self.assertIsNotNone(out)
            expected = self.full()
            torch.testing.assert_close(out[0], expected[0], atol=1e-11, rtol=0)
            self.assertLess(out[2].abs().max().item(), 1e-9)
            self.assertFalse(out[3].any())
        self.assertEqual(self.local.stats["factorizations"], 1)
        self.assertEqual(self.local.stats["accepted"], 3)

    def test_change_and_reseed(self):
        self.d[2, -3, N] = 0.0001
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))
        self.full(self.local)
        self.assertIsNotNone(self.local.attempt(self.d, self.planes, self.h))
        self.assertEqual(self.local.stats["factorizations"], 2)
        self.planes[1][:, -1] = 1
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))

    def test_singular_and_hard_stop(self):
        self.local.H.zero_()
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))
        self.full(self.local)
        self.local.reactions[:, -1] = 1
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))

    def test_hard_and_compliant_sides_together(self):
        self.planes[0][:, -2:] = self.d[:, -5:-3, :N]
        self.planes[1][:, -2] = 4.0
        self.full(self.local)
        self.assertTrue((self.local.reactions[:, -2] > 0).all())
        self.d[:, -5, 4] = 0.01
        self.d[:, -3, 4] = 0.01 * self.h**2
        self.planes[0][:, -2:] = self.d[:, -5:-3, :N]
        current = self.local.attempt(self.d, self.planes, self.h)
        self.assertIsNotNone(current)
        torch.testing.assert_close(current[0], self.full()[0], rtol=0, atol=1e-11)

    def test_foot_regime_change_requires_full_solve(self):
        free, sliding = self.local.regime
        self.local.regime = (~free, sliding)
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))
        self.assertEqual(self.local.stats["equation_reject"], 1)

    def test_new_joint_limit_cannot_be_ignored(self):
        self.planes[1][:, 1] = 0.1
        self.assertIsNone(self.local.attempt(self.d, self.planes, self.h))

    def test_invalid_integrated_state_restarts_from_original(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from dip_batch import Batch
        from dip_schur import enable_schur

        b = Batch.__new__(Batch)
        b.lifters = True
        b.n = 1
        b.state = ("q", "v", "errors")
        b.q = torch.ones(1, 1)
        b.v = b.q.clone()
        b.errors = torch.zeros(1, 6)
        b.limits = torch.ones(6)
        b.graph = SimpleNamespace(replay=lambda: None)
        b.needs_retry = torch.tensor([True])
        b.command = torch.zeros_like(b.q)
        b.retry_count = 0
        b.work = SimpleNamespace(q=b.q.clone(), v=b.v.clone(), errors=b.errors.clone())
        stats = enable_schur(b)
        starts = []

        def tick(retry, *args, **kwargs):
            starts.append(float(retry.q.item()))
            if hasattr(retry, "schur_stats"):
                retry.schur_stats["accepted"] += 1
                retry.q += 8
                retry.errors[:, 4] = 2
            else:
                retry.q += 1

        with patch.object(Batch, "tick", tick):
            b.replay(torch.ones_like(b.q))
        self.assertEqual(starts, [1, 1])
        self.assertEqual(b.q.item(), 2)
        self.assertEqual(stats["substep_fallback"], 1)
        self.assertFalse(b.errors.any())
