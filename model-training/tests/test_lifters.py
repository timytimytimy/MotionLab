import unittest
from types import SimpleNamespace

import numpy as np
import torch
from dip_lifters import Compression, Excursions, constrained_step
from high_knee import RADIUS, hertz
from scipy.interpolate import CubicSpline


class TestLifters(unittest.TestCase):
    def test_compression_matches_potential_and_internal_pair(self):
        class Rig:
            anc = torch.ones(2, 2)

            def point(self, axis, points, mask):
                return torch.eye(2, dtype=torch.double)[None, :, None, :].expand(
                    1, 2, 3, 2
                )

        tissue = SimpleNamespace(mass=80, pairs=[(0, 1, [0, 0, 0], 0.1, 0)])
        c = Compression(tissue, Rig(), "cpu")
        p = torch.zeros(1, 2, 4, 3, dtype=torch.double)
        p[:, :, 1:] = torch.eye(3)
        p[0, 1, 0, 1] = RADIUS + 0.09
        tau, f, e = c.apply(p, None)
        expected, energy = hertz(0.01, 80)
        np.testing.assert_allclose(tau, [[-expected, expected]])
        self.assertAlmostEqual(f.item(), expected)
        self.assertAlmostEqual(e.item(), energy)

    def test_spline_moment_is_negative_derivative(self):
        grid = np.arange(5.0)
        fn = CubicSpline(grid, np.stack([grid**3, grid**2], 1))
        knee = SimpleNamespace(routes=[([4, 3], 1, 0, fn)])
        paths = Excursions(
            SimpleNamespace(ids=[3, 1, 4], routes=SimpleNamespace(knee=knee)), "cpu"
        )
        x = torch.tensor([[0.0, 2.5]], dtype=torch.double)
        lengths = x.new_zeros(1, 3)
        arms = x.new_ones(1, 3, 2)
        paths.apply(x, lengths, arms)
        np.testing.assert_allclose(lengths, [[6.25, 0, 15.625]])
        np.testing.assert_allclose(arms, [[[-5, 0], [1, 1], [-18.75, 0]]])

    def test_unilateral_does_not_lock_free_axis(self):
        H = torch.eye(2, dtype=torch.double)[None]
        J = H[:, :1]
        r = H.new_tensor([[[2.0], [-3.0]]])
        zeros = H.new_zeros(1, 1)
        for sign in [1, -1]:
            a, lam, status = constrained_step(
                H, r * 0, -sign * r, J, zeros, zeros, 0.0005
            )
            self.assertEqual(status.item(), 0)
            np.testing.assert_allclose(a.flatten(), [max(0, -sign * 2), 3 * sign])
            self.assertEqual(lam.item(), max(sign * 2, 0))

    def test_sparse_hinges_against_kkt(self):
        from dip_lifters import hinge_step

        torch.manual_seed(5)
        A = torch.randn(8, 5, 5, dtype=torch.double)
        H = A @ A.mT + torch.eye(5)
        a = torch.randn(8, 5, 1, dtype=torch.double)
        r = torch.randn_like(a)
        ids = torch.tensor([0, 2, 4])
        basis = torch.eye(5, dtype=torch.double)[ids].expand(8, -1, -1)
        J = torch.cat([basis, -basis, H[:, :2] * 0], 1)
        rhs = H.new_full((8, 8), -0.25)
        lam = torch.zeros_like(rhs)
        fast = hinge_step(H, r, a, ids, rhs, lam, 0.0005, torch.linalg.solve_ex)
        full = constrained_step(H, r, a, J, rhs, lam, 0.0005)
        for x, y in zip(fast, full, strict=True):
            torch.testing.assert_close(x, y)
