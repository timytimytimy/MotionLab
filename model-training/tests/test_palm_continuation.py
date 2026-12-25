import unittest
import numpy as np
from palm_continuation import follow


class TestFollow(unittest.TestCase):
    def setUp(self):
        self.bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]])

    def test_redundant(self):
        z = follow(
            lambda q: np.array([q.sum() - 1.5]),
            np.zeros(2),
            self.bounds,
            np.array([1.0, 0.0]),
        )
        np.testing.assert_allclose(z, [1.0, 0.5], atol=1e-9)

    def test_unreachable(self):
        z = follow(lambda q: np.array([q.sum() - 3]), np.zeros(2), self.bounds, None)
        self.assertIsNone(z)

    def test_branch(self):
        for sign in (-1, 1):
            z = follow(
                lambda q: np.array([q[0] ** 2 - 0.25]),
                np.zeros(2),
                self.bounds,
                np.array([sign * 0.6, 0.0]),
            )
            self.assertAlmostEqual(z[0], sign * 0.5)
