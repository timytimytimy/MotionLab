"""Isolated checks for deep commands."""

import unittest

import numpy as np

from motionlab.experiments.studies.deep_commands.deep_commands import command_forecast


class FullSequenceTest(unittest.TestCase):
    def test_depth_conditioned_prediction_uses_shared_initial_body_and_no_phase(self):
        code = np.array([[1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])
        h = np.tanh(code * 11)
        commands = np.array([-1.0, 1.0])
        signals = np.zeros((2, 3, 3))
        signals[:, 0] = 11 * code[0]
        signals[1, 1:] = 3.0
        weights = command_forecast(h, code, signals, commands)
        for c in [-1.0, -0.5, 0.0, 1.0]:
            r = (1 + c) / 2
            obs = signals[0] * (1 - r) + signals[1] * r
            pred = np.column_stack((h[:-1], c * h[:-1])) @ weights
            np.testing.assert_allclose(
                (obs[1:] + pred) * 0.5, 11 * code[1:], atol=1e-10
            )
        signals[1, 0] += 0.2
        with self.assertRaises(ValueError):
            command_forecast(h, code, signals, commands)
