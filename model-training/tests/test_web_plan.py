import unittest
from types import SimpleNamespace

import numpy as np
import torch
from web_learn import Interpolant
from web_plan import forecast, solve


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.teacher = SimpleNamespace(pi=SimpleNamespace(obs_norm=torch.nn.Identity()))

    def forward(self, rows):
        return (SimpleNamespace(mean=rows[:, :438]),)


class WebPlan(unittest.TestCase):
    def test_bounded_optimum(self):
        u = solve(np.eye(3), np.array([-3.0, 0.7, 3.0]), np.array([0.5, 0.5, 0.5]), 1.0)
        np.testing.assert_allclose(u, [0, 0.6, 1], atol=1e-6)

    def test_predictor_carries_fibers_and_activation(self):
        class Case:
            def step(self, L, prev, x, h):
                return prev + L, prev + x, 0.0

        state = np.array([2.0])
        act = np.array([0.5])
        result = forecast(
            Case(),
            np.array([0.5]),
            np.array([1.0]),
            state,
            act,
            np.array([1.0]),
            np.array([[0.01, 0.04, 0]]),
            2,
        )
        np.testing.assert_allclose(result, [0.5 * (2.5 + 2.5 + 0.52)])
        np.testing.assert_array_equal(state, [2.0])
        np.testing.assert_array_equal(act, [0.5])

    def test_interpolation_without_reference_or_phase(self):
        g = torch.Generator().manual_seed(7)
        rows = torch.randn(10, 5842, generator=g)
        targets = torch.rand(10, 438, dtype=torch.float64, generator=g)
        p = Interpolant(Encoder(), rows)
        self.assertLess(p.fit(rows, targets), 1e-12)
        swapped = rows.flip(0)
        swapped[:, 2141:] = 999
        torch.testing.assert_close(
            p(swapped)[0].mean, targets.flip(0), rtol=0, atol=1e-10
        )
