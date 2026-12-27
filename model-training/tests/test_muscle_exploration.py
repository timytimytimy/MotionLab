import unittest
from unittest.mock import patch

import torch
from lifters_rebase import direct_input
from muscle_exploration import Exploring, axis_scale, conditional, directions


class ExplorationTest(unittest.TestCase):
    def test_sequence_likelihood_and_gradient(self):
        means = torch.tensor([0.2, -0.4, 0.3], dtype=torch.double, requires_grad=True)
        actions = torch.tensor([0.1, 0.25, -0.2], dtype=torch.double)
        rho = means.new_tensor([0, 0.9, 0.9])
        log = (
            conditional(means, means.roll(1), actions.roll(1), 0.4, rho)
            .log_prob(actions)
            .sum()
        )
        t = torch.arange(3)
        cov = 0.16 * 0.9 ** ((t[:, None] - t).abs().double())
        target = torch.distributions.MultivariateNormal(means, cov).log_prob(actions)
        torch.testing.assert_close(log, target)
        torch.testing.assert_close(
            torch.autograd.grad(log, means)[0], torch.autograd.grad(target, means)[0]
        )

    def test_reset_history_and_full_support(self):
        x = torch.ones((1, 2692), dtype=torch.double)
        obs = Exploring.encode_history(None, x, None)
        self.assertEqual(obs.shape, (1, 5823))
        self.assertTrue((obs[:, 5384:] == 0).all())
        scale = axis_scale(438, 12)
        self.assertAlmostEqual(float(scale.square().sum()), 438)
        self.assertTrue((scale > 0).all())
        with self.assertRaises(ValueError):
            directions([], [], [])

    def test_projection_ignores_stale_context_and_preserves_input(self):
        x = torch.zeros(2, 2692, dtype=torch.double)
        context = torch.full((2, 6), 3.0)

        def projection(obs, geometry):
            self.assertEqual(geometry, 42)
            return obs.fill_(2.0)

        with patch("lifters_rebase.precise_rows", side_effect=projection):
            out = direct_input(x, context, geometry=42)
        self.assertTrue((x == 0).all())
        self.assertTrue((out[:, :2686] == 2).all())
        self.assertTrue((out[:, 2686:] == 3).all())
        with self.assertRaises(ValueError):
            direct_input(x, context[:, :4])
