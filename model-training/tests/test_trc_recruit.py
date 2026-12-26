import unittest

import numpy as np
from trc_recruit import solve


class Recruitment(unittest.TestCase):
    def test_equal_solution_keeps_prior(self):
        prior = np.array([0.25, 0.5])
        x, residual, _ = solve(np.ones((1, 2)), np.array([0.75]), prior)
        np.testing.assert_allclose(x, prior)
        self.assertEqual(residual, 0)

    def test_antagonist(self):
        x, e, _ = solve(np.array([[1.0, -1.0]]), np.array([-0.7]), np.array([0.0, 0.0]))
        np.testing.assert_allclose(x, [0.0, 0.7])
        self.assertEqual(e, 0)

    def test_shared_tendon(self):
        M = np.array([[1.0], [1.0]])
        rhs = np.array([0.1, 0.9])
        x, residual, w = solve(M, rhs, np.zeros(1))
        self.assertAlmostEqual(x[0], 0.5)
        self.assertAlmostEqual(residual, 0.4)
        self.assertAlmostEqual(w @ rhs - np.maximum(w @ M, 0).sum(), residual)
