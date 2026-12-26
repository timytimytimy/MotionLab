import unittest
from types import SimpleNamespace

import numpy as np
import torch
from dip_backend import resolve
from dip_batch_task import VectorDip
from dip_curves import cubic
from muscle_qp import allocate


class BatchTest(unittest.TestCase):
    def test_dispatch(self):
        self.assertEqual(resolve(None), "reference")
        self.assertEqual(resolve("cuda"), "cones")
        self.assertEqual(resolve("cpu"), "newton")
        with self.assertRaises(ValueError):
            resolve("cpu", "hybrid")
        with self.assertRaises(ValueError):
            resolve("cuda", "reference")

    def test_hermite(self):
        x = np.array([-2.0, -0.1, 1.0, 1.1])
        y = x**3 - 2 * x + 1
        a, b, c, d = cubic(x, y, 3 * x * x - 2).T
        t = np.diff(x) * 0.75
        z = x[:-1] + t
        np.testing.assert_allclose(a + t * (b + t * (c + t * d)), z**3 - 2 * z + 1)
        np.testing.assert_allclose(2 * c + 6 * t * d, 6 * z)

    def test_recruitment_changes_active_set(self):
        generator = torch.Generator().manual_seed(7)
        n, k, m = 8, 6, 28

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=generator)

        w = VectorDip.__new__(VectorDip)
        w.b = SimpleNamespace(q=rand(n, k), v=rand(n, k), solve=torch.linalg.solve_ex)
        w.A = rand(k, m) / 6
        w.basis = rand(2, k)
        w.bias = rand(m).clamp(0, 1)
        w.mult = torch.zeros(n, k, dtype=torch.double)
        w.span = 1.0
        w.pos = w.vel = slice(None)
        w.q0 = 0.0
        w.eye = 0.01 * torch.eye(k, dtype=torch.double)
        w.filtered = torch.zeros(n, 2, dtype=torch.double)
        w.qp_error = torch.zeros(n)
        w.invalid = torch.zeros(n, dtype=torch.bool)
        for sign in [-1, 1]:
            action = rand(n, 4).clamp(-1, 1)
            action[:, -2] = sign
            u = w.command(action)
            self.assertFalse(w.invalid.any())
            y = 2 * sign * w.b.q + 0.1 * action[:, -1:] * w.b.v + w.filtered @ w.basis

            def cost(v, y=y):
                du = v - w.bias
                return 0.01 * du.square().sum(1) + (du @ w.A.T - y).square().sum(1)

            other = np.stack(
                [
                    allocate(w.A.numpy(), z.numpy(), w.bias.numpy())
                    for z in y + w.A @ w.bias
                ]
            )
            np.testing.assert_allclose(
                cost(u), cost(torch.tensor(other)), rtol=1e-7, atol=1e-8
            )
