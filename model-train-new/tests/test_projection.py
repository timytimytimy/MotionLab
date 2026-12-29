import unittest
import torch
from motionlab.infra.projection import StaticProduct


class Projection(unittest.TestCase):
    def test_repeated_outer(self):
        for n, r, h, d in [(4, 3, 7, 9), (1, 5, 4, 1)]:
            c = torch.randn(n, r, dtype=torch.double)
            w = torch.randn(r * h, d, dtype=torch.double)
            phi = StaticProduct(c, w)
            direct = StaticProduct(c, w, ceiling=1)
            self.assertIsNone(direct.matrix)
            for _ in range(4):
                x = torch.randn(n, h, dtype=torch.double)
                torch.testing.assert_close(phi(x), direct(x), rtol=1e-12, atol=1e-12)
            w.add_(0.1)
            with self.assertRaises(ValueError):
                phi(x)
