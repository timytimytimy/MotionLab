import unittest

import numpy as np
from surface_distance import nearest


class Distance(unittest.TestCase):
    def check(self, a, b, d):
        for x, y in ((a, b), (b, a)):
            value, p, q = nearest(np.array([x], float), np.array([y], float))
            self.assertAlmostEqual(value, d)
            self.assertAlmostEqual(np.linalg.norm(p - q), d)

    def test_interior_and_crossing(self):
        a = [[0, 0, 0], [5, 0, 0], [0, 5, 0]]
        self.check(a, [[1, 1, 1], [2, 1, 2], [1, 2, 2]], 1.0)
        self.check(a, [[1, 1, -1], [1, 1, 1], [2, 1, 0]], 0.0)

    def test_edge(self):
        self.check(
            [[-1, 0, 0], [1, 0, 0], [0, 0, -1]], [[0, -2, 1], [0, 2, 1], [0, 0, 2]], 1.0
        )

    def test_degenerate(self):
        self.check([[0, 0, 0]] * 3, [[0, 0, 2], [1, 0, 2], [2, 0, 2]], 2.0)
