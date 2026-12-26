import unittest

import numpy as np
import torch
from squat_readout import features, inverse, joint_fit
from squat_student import request


class Transfer(unittest.TestCase):
    def test_inverse_interior(self):
        A = np.eye(3)
        base = np.full(3, 0.5)
        U = np.array([[0.29, 0.6, 0.18], [0.2, 0.1, 0.7]])
        np.testing.assert_allclose(inverse(A, base, U), 1.01 * (U - base))

    def test_observation_only(self):
        flags = torch.tensor([0.0, 1.0, 0.0])
        labels = request(0.12, flags)
        self.assertEqual(labels.shape, (3, 3))
        torch.testing.assert_close(labels[0], labels[2])
        np.testing.assert_array_equal(
            features(flags.numpy().astype(bool), np.zeros((3, 1))),
            [[1, 0, 0], [0, 1, 0], [1, 0, 0]],
        )

    def test_joint_recovery_without_saved_policy(self):
        rng = np.random.default_rng(33)
        q, v = rng.normal(size=(2, 64, 3)) * 0.05
        F = rng.normal(size=(64, 4))
        target = rng.normal(size=(4, 3)) * 0.02
        gains = np.array([0.3, -0.7])
        y = F @ target + q * gains[0] + v * gains[1]
        A = np.eye(3)
        base = np.full(3, 0.5)
        W, g = joint_fit(q, v, F, A, base, base + y / 1.01)
        np.testing.assert_allclose(g, gains, atol=1e-5)
        np.testing.assert_allclose(W, target, atol=1e-5)
