import unittest

import numpy as np
from knee_support import min_error


class Support(unittest.TestCase):
    def test_conflicting_support(self):
        g = np.zeros((8, 2))
        g[2] = 1
        g[6:] = np.eye(2)
        rhs = np.zeros(8)
        rhs[2] = 1
        rhs[6:] = 1

        def error(indices, bounds):
            return min_error(
                g, rhs, np.zeros((2, 1)), np.zeros(2), np.array(indices), bounds
            )[0]

        free = [(0, None)] * 2
        for i in [0, 1]:
            self.assertEqual(error([i], free), 0)
        self.assertAlmostEqual(error([0, 1], free), 0.5)
        self.assertAlmostEqual(error([0, 1], [(0.2, 0.2), (0.8, 0.8)]), 0.8)

    def test_isotropic(self):
        from support_cone import solve

        J = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
        M = np.array([[0.0], [0.0], [0.0], [2.0]])
        for obj in ["shear", "reserve"]:
            f, a, _, _ = solve(
                J, np.ones((1, 2)), M, np.array([10.0, 3.0, 4.0, 1.0]), obj
            )
            np.testing.assert_allclose(f, [[10, 3, 4]], atol=1e-6)
            self.assertAlmostEqual(a[0], 0.5)
            with self.assertRaises(RuntimeError):
                solve(J, np.ones((1, 2)), M, np.array([10.0, 8.0, 8.0, 1.0]), obj)
