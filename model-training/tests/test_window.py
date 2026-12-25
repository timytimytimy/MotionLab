import unittest

import torch
from r1_window import window


class Window(unittest.TestCase):
    def test_batch(self):
        for dtype in (torch.float32, torch.float64):
            p = torch.zeros(3, dtype=dtype)
            history = torch.full((3, 3), -torch.inf, dtype=dtype)
            hit = torch.zeros(3, dtype=torch.bool)
            for i in range(6):
                d = torch.tensor(
                    [
                        [0.02, 0.01],
                        [0.01, -0.005] if i % 2 else [-0.005, 0.01],
                        [0.01, 0.01],
                    ],
                    dtype=dtype,
                )
                history, hit, p, r = window(
                    d,
                    p * 0 + 0.4,
                    history,
                    hit,
                    p,
                    0.99,
                    torch.tensor([False, False, i == 3]),
                )
                self.assertEqual(hit.tolist(), [i >= 3, False, False])
            d = torch.full((3, 2), -0.4, dtype=dtype)
            _, _, p, _ = window(
                d, p * 0 + 0.4, history, hit, p, 0.99, torch.zeros_like(hit)
            )
            self.assertEqual(p.tolist(), [2.0, 0.0, 0.0])

    def test_phase(self):
        x = torch.tensor(
            [[-0.20, -0.17], [-0.20, -0.17]], dtype=torch.double, requires_grad=True
        )

        def f(y):
            return window(
                y,
                y.new_full((2,), 0.4),
                y.new_full((2, 3), -0.1),
                torch.tensor([False, True]),
                y.new_zeros(2),
                0.997,
                torch.tensor([False, False]),
            )[3]

        self.assertTrue(torch.autograd.gradcheck(f, (x,)))
        g = torch.autograd.grad(f(x).sum(), x)[0]
        self.assertGreater(g[0].sum(), 0)
        self.assertLess(g[1].sum(), 0)
        for h in (0.001, 0.0001, 0.00001):
            torch.testing.assert_close(
                (f(x + h) - f(x - h)) / (2 * h), g.sum(-1), atol=1e-8, rtol=1e-3
            )
