import unittest
import numpy as np
from bar_surface import edge_point
from upper_joint import closest


class Tests(unittest.TestCase):
    def test_gap(self):
        a = np.array([[[1.0, -2.0, 0.1], [1.0, -1.0, 0.2], [2.0, -1.0, 0.3]]])
        t = np.concatenate([a, a * [1, -1, 1]])
        self.assertAlmostEqual(np.linalg.norm(closest(t.reshape(-1, 3))[:2]), 1)
        self.assertAlmostEqual(np.linalg.norm(edge_point(t)[:2]), np.sqrt(2))

    def test_edge(self):
        a = np.array([[[1.0, -2.0, 0.1], [1.0, 2.0, 0.3], [2.0, -1.0, 0.3]]])
        np.testing.assert_allclose(edge_point(a), [1, 0, 0.2])
        with self.assertRaises(ValueError):
            edge_point(a + [0, 0, 1.1])
        with self.assertRaises(ValueError):
            edge_point(a - [1.25, 0, 0])
