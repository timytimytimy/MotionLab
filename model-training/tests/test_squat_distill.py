import unittest
from types import SimpleNamespace

import numpy as np
import torch
from squat_distill import Student, perturb


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.teacher = SimpleNamespace(pi=SimpleNamespace(obs_norm=torch.nn.Identity()))

    def forward(self, rows):
        return (SimpleNamespace(mean=rows[:, :438]),)


class Distill(unittest.TestCase):
    def test_state_only_and_reordered(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(12, 5850, generator=g)
        u = torch.rand(12, 438, generator=g, dtype=torch.float64)
        p = Student(Encoder(), x)
        self.assertLess(p.fit(x, u), 1e-6)
        reordered = x.flip(0)
        reordered[:, -32:] = 100
        torch.testing.assert_close(p(reordered)[0].mean, u.flip(0), atol=1e-6, rtol=0)

    def test_ambiguous(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            Student(Encoder(), torch.zeros(5, 5850))

    def test_cem_preserves_seed_and_bounds(self):
        u = np.random.default_rng(1).uniform(size=(30, 438)).astype(np.float32)
        np.testing.assert_array_equal(perturb(u, np.zeros((4, 4))), u)
        y = perturb(u, np.full((4, 4), 10.0))
        self.assertTrue(((y >= 0) & (y <= 1)).all())
