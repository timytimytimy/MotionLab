import unittest
import itertools
import numpy as np
from edge_plan import reroute, solve


class TestPlan(unittest.TestCase):
    def test_disconnect(self):
        for label in ("hit", "unknown"):
            self.assertIsNone(reroute([[(np.ones(1), 0)]] * 2, lambda a, b: label)[0])

    def test_alternative(self):
        nodes = [
            [(np.zeros(1), 0)],
            [(np.zeros(1), 0), (np.ones(1), 1)],
            [(np.zeros(1), 0)],
        ]
        order, cache = reroute(
            nodes, lambda a, b: "hit" if np.all(a == b) else "separated"
        )
        self.assertEqual(order, [0, 1, 0])
        self.assertEqual(len(cache), 4)

    def test_exhaustive(self):
        rng = np.random.default_rng(97)
        for _ in range(50):
            nodes = [[(rng.normal(size=5), 0) for _ in range(2)] for i in range(5)]
            blocked = {
                k
                for k in itertools.product(range(4), range(2), range(2))
                if rng.random() < 0.4
            }

            def score(order):
                if order is None or any(
                    (i, u, v) in blocked
                    for i, (u, v) in enumerate(zip(order, order[1:]))
                ):
                    return np.inf
                return np.max(
                    abs(
                        np.diff(
                            [r[j][0] for r, j in zip(nodes, order, strict=True)], axis=0
                        )
                    )
                )

            opt = min(map(score, itertools.product(range(2), repeat=5)))
            actual = solve(nodes, blocked)
            self.assertEqual(actual is None, np.isinf(opt))
            self.assertEqual(score(actual), opt)
