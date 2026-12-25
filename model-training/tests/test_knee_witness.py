import unittest

import numpy as np
from knee_witness import analyze


class Coupling(unittest.TestCase):
    def data(self, second):
        A = np.zeros((4, 436))
        A[:2, :2] = [[1, second], [1, 0]]
        A[2, 2] = A[3, 3] = 1
        return analyze(
            A,
            np.zeros(436),
            np.ones(436),
            np.array([0.8, 0.2, 0.4, 0.5]),
            [str(i) for i in range(436)],
            ["x", "y", "sternoclavicular_a", "acromioclavicular_b"],
            np.ones(436),
        )

    def test_capacity(self):
        rows, witness, _ = self.data(0.3)
        self.assertTrue(all(r["gap"] == 0 for r in rows))
        self.assertEqual(len(witness), 4)
        for w in witness:
            self.assertAlmostEqual(w["factor"], 2.0)
            self.assertLess(w["without_norm"], 1e-8)
        self.assertEqual(self.data(1.0)[1], [])

    def test_missing_direction(self):
        rows, witness, _ = self.data(0.0)
        self.assertTrue(all(r["gap"] == 0 for r in rows))
        self.assertEqual(len(witness), 4)
        for w in witness:
            self.assertEqual(w["factor"], "infeasible")
            self.assertGreater(w["work"], 0)

    def test_pairs(self):
        from knee_pairs import pairs
        from scipy.optimize import lsq_linear

        rng = np.random.default_rng(64)
        for k in (0, 1, 2, 7):
            M = rng.normal(size=(8, k))
            for y in [M @ rng.random(k), rng.normal(size=8) * 2]:
                results = list(pairs(M, y))
                self.assertEqual(len(results), 28)
                for i, j, gap, w in results:
                    m = M[[i, j]]
                    b = y[[i, j]]
                    d = (
                        np.linalg.norm(
                            lsq_linear(m, b, bounds=(0, 1), method="bvls").fun
                        )
                        if k
                        else np.linalg.norm(b)
                    )
                    self.assertLessEqual(gap, d + 1e-8)
                    self.assertEqual(gap > 1e-6, d > 1e-6)
