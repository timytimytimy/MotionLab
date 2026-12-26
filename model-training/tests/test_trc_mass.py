import unittest

import numpy as np
from trc_family import summary
from trc_mass import moment


class Budget(unittest.TestCase):
    def test_pivot_and_sign(self):
        axis = np.array([0, 1, 0])
        pos = np.array([2.0, 1, 1])
        anchor = np.array([1.0, 1, 1])
        gravity = np.array([0.0, 0, -10])
        self.assertAlmostEqual(moment(pos, anchor, axis, 3, gravity), -30)
        self.assertAlmostEqual(moment(pos + 4, anchor + 4, -axis, 3, gravity), 30)

    def test_families_partition(self):
        rows = list(
            summary(
                "test",
                [("IL_R5_l", 0.1, 10), ("IL_R6_r", -0.2, 15), ("IL_L2_r", 0.0, 1)],
            )
        )
        self.assertEqual(len(rows), 2)
        x = next(r for r in rows if r["family"] == "IL_R")
        self.assertEqual(x["gross_extension_Nm"], 1)
        self.assertEqual(x["gross_flexion_Nm"], 3)
        for f in [0, -1, np.nan]:
            with self.assertRaises(ValueError):
                list(summary("invalid", [("IL_R6_r", 0.2, f)]))

    def test_inverse_endpoints_and_jump_rejection(self):
        from trc_realize import invert

        def f(u):
            return np.array([u[0] ** 2, 1 - u[1] ** 2, 2.0])

        a = np.zeros(3)
        b = np.ones(3)
        v = np.array([0.81, 0.75, 2.0])
        act, out = invert(f, a, b, v, f(a), f(b))
        np.testing.assert_allclose(out, v, atol=1e-8)
        np.testing.assert_allclose(act, [0.9, 0.5, 0], atol=1e-8)
        with self.assertRaises(ValueError):
            invert(f, a, b, v + 1, f(a), f(b))
        with self.assertRaises(ValueError):
            invert(lambda u: np.round(f(u)), a, b, v, f(a), f(b))

    def test_static_constraint_is_not_soft(self):
        from trc_realize import solve

        G = np.zeros((8, 1))
        G[0, 0] = 1
        C = np.array([[1.0], [1.0]])
        rhs = np.array([1.0, 0, 0, 0, 0, 0, 1.0, 0.0])
        contacts, force, error = solve(
            G, C, np.zeros(1), np.ones(1), rhs, np.array([0])
        )
        np.testing.assert_allclose([contacts[0], force[0], error], [1, 1, 1])
