import unittest
import numpy as np
from bar_balance import balance
from bar_capacity import bracket
from bar_cone import test_cone as cone


class TestBar(unittest.TestCase):
    def setUp(self):
        W = np.zeros((6, 18))
        for j in (0, 6, 9, 15):
            W[:3, j : j + 3] = np.eye(3)
        for j in (3, 12):
            W[3:, j : j + 3] = np.eye(3)
        A = np.zeros((18, 2))
        A[8, 0] = A[17, 1] = 1.0
        self.args = (
            A,
            np.zeros(2),
            np.array([20.0, 30.0]),
            np.zeros(18),
            np.eye(18),
            W,
        )
        self.g = np.array([0.0, 0.0, -10.0])
        self.N = np.array([self.g / 10] * 2)

    def test_interval(self):
        for inner in (True, False):
            np.testing.assert_allclose(
                bracket(*self.args, self.g, self.N, 0.5, 16, inner), [0, 5]
            )
            np.testing.assert_allclose(
                bracket(*self.args, self.g, -self.N, 1, 16, inner), [0, 0]
            )

    def test_equilibrium(self):
        for kg in (3, 6):
            w = np.r_[self.g * kg, np.zeros(3)]
            v = balance(*self.args, w)[0]
            self.assertAlmostEqual(v, max(0, kg - 5) * 5, places=6)
            self.assertAlmostEqual(
                cone(*self.args, w, self.N, 0.5)["residual_Nm"], v, places=4
            )
            self.assertGreater(cone(*self.args, w, -self.N, 1)["residual_Nm"], 1)

    def test_oblique(self):
        self.args[0][6, 0] = self.args[0][15, 1] = 0.7
        g = self.g + [-7, 0, 0]
        for mu, cap in ((0.6, 0), (0.8, 5)):
            for inner in (True, False):
                np.testing.assert_allclose(
                    bracket(*self.args, g, self.N, mu, 32, inner), [0, cap], atol=1e-8
                )
