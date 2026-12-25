import itertools
import unittest
import numpy as np
from palm_graph import minimax


class TestGraph(unittest.TestCase):
    def test_compare_exhaustive(self):
        rng = np.random.default_rng(94)
        for _ in range(10):
            nodes = [
                [(rng.normal(size=5), rng.random()) for j in range(k)]
                for k in (3, 1, 2, 3, 2, 2)
            ]

            def score(order):
                path = [row[i][0] for row, i in zip(nodes, order, strict=True)]
                return np.max(abs(np.diff(path, axis=0)))

            choices = itertools.product(*(range(len(r)) for r in nodes))
            self.assertAlmostEqual(
                score(minimax(nodes)), min(score(k) for k in choices)
            )

    def test_gap(self):
        with self.assertRaises(ValueError):
            minimax([[(np.zeros(1), 0)], [], [(np.ones(1), 1)]])

    def test_single(self):
        self.assertEqual(minimax([[(np.zeros(1), 1), (np.ones(1), 0)]]), [1])
