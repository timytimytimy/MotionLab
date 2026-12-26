"""Normal force and action mapping invariants independent of the human assets."""

import unittest
from types import SimpleNamespace

import numpy as np


class BackwardEuler(unittest.TestCase):
    def test_compression_and_separation(self):
        from rib_backward import CLEARANCE, K_N_M, Backward

        h = 0.0005
        m = SimpleNamespace(
            opt=SimpleNamespace(timestep=h), dof_damping=np.array([2.0, 3.0])
        )
        d = SimpleNamespace(
            qvel=np.array([-0.4, 0.4]), time=0.0, qfrc_applied=np.zeros(2)
        )
        s = Backward(None)
        s.gaps = np.array(list(CLEARANCE.values())) + np.array([0.0001, -0.0001])
        s.J = np.eye(2)
        M = np.diag([2.0, 1.0])
        s.prepare_step(m, d, np.eye(2), M)
        a = np.array([20.0, 10.0])
        v = d.qvel + h * np.linalg.solve(M + h * np.diag(m.dof_damping), M @ a)
        expected = K_N_M * np.maximum(np.array([-0.0001, 0.0001]) - v * h, 0)
        self.assertGreater(expected[0], 0)
        self.assertEqual(expected[1], 0)
        np.testing.assert_allclose(s.reduced(a), expected)
        s.apply(d, a)
        np.testing.assert_allclose(d.qfrc_applied, expected)
        with self.assertRaises(ValueError):
            s.check_step(m, d.qvel)
        s.predicted.clear()
        s.check_step(m, v)
        work = s.work((s.gaps + v * h) * 1000)
        self.assertLess(work["actual_balance_J"], 0)
        self.assertAlmostEqual(work["geometry_error_J"], 0)

    def test_action_mapping(self):
        from stand_residual import odds

        p = np.linspace(0.0, 1.0, 41)
        np.testing.assert_allclose(odds(p, p * 0), p)
        for sign in (-1, 1):
            np.testing.assert_allclose(odds(p, sign * np.ones_like(p)), (1 + sign) / 2)
        u = np.array([odds(p, np.full_like(p, a)) for a in np.linspace(-1, 1, 11)])
        self.assertTrue((np.diff(u, axis=0) >= 0).all())
        for bad in (p * 2, np.full_like(p, np.nan), p[:-1]):
            with self.assertRaises(ValueError):
                odds(p, bad)
