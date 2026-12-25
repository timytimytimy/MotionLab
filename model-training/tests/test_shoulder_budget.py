import unittest

import numpy as np
from shoulder_budget import separator


class TestCone(unittest.TestCase):
    def test_opposed(self):
        M = np.array([[1.0, -1.0], [1.0, 1.0]])
        w, _, raw = separator(M, np.array([0.0, -2.0]))
        self.assertAlmostEqual(w[1], -1.0)
        self.assertLess(raw, 1e-12)

    def test_roundoff(self):
        M = np.array([[1.0, -1e-16]])
        w, _, raw = separator(M, np.array([-2.0]))
        self.assertGreater(raw, 0)
        self.assertGreater(-2 * w[0] - raw * 1e6, 1.99)

    def test_spanning(self):
        M = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([-2.0, 1.0])
        w, _, _ = separator(M, t)
        self.assertAlmostEqual(w @ t, 0.0)
