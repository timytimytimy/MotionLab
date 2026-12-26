import unittest

import numpy as np
import torch
from explore_ppo import Explorer, code
from test_whole_body_ab import Net, Teacher
from torch import nn


class ExploreTest(unittest.TestCase):
    def test_time_scale(self):
        a = code([7, 1, 0, 0], 438, 100)
        b = code([7, 1, 0, 0], 438, 0)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertAlmostEqual(a.std(), 1, delta=0.03)
        self.assertAlmostEqual(
            np.corrcoef(a[1:].flatten(), a[:-1].flatten())[0, 1],
            np.exp(-0.1),
            delta=0.01,
        )

    def test_condition(self):
        p = Explorer.__new__(Explorer)
        nn.Module.__init__(p)
        p.net, p.teacher = Net(), Teacher()
        p.net.log_std = nn.Parameter(torch.full((438,), -7.0))
        p.configure("s64", torch.randn(438, 128))
        x = torch.randn(1, 5810)
        p.z = torch.randn(2, 64)
        deterministic = p(p.condition(x, 0, False))[0]
        noisy = p(p.condition(x, 0, True))[0]
        self.assertFalse(torch.equal(noisy.mean, deterministic.mean))
        noisy.mean.sum().backward()
        self.assertGreater(p.mix.grad.norm().item(), 0)
        torch.testing.assert_close(p.mix.norm(dim=1), torch.ones(438))
        self.assertTrue(
            torch.equal(p(p.condition(x, 1, False))[0].mean, deterministic.mean)
        )

    def test_offset(self):
        step = torch.tensor(4.58e-8)
        self.assertEqual((-7 + step).item(), -7)
        self.assertGreater(torch.exp(step.double()).item(), 1)
