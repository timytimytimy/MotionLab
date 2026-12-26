import unittest

import numpy as np
from trc_effort import effort
from trc_hand_action import pulse
from trc_pinky import split
from trc_spacing import ordered
from trc_squeeze import squeeze


class Spacing(unittest.TestCase):
    def test_reflection_and_crossing(self):
        x = np.array([10.0, 22.0, 34.0, 31.0])
        np.testing.assert_allclose(ordered(-x, -1), ordered(x, 1))
        self.assertLess(min(ordered(x, 1)), 0)
        self.assertGreater(min(ordered(np.sort(x), 1)), 0)

    def test_signed_normal_and_slide(self):
        axis = np.array([0.0, 0.0, 1.0])
        p = np.array([2.0, 3.0, 0.0])
        v = np.array([4.0, 5.0, 6.0, 0.0, 0.0, 0.0])
        n, t, l = split(axis, np.zeros(3), p, np.eye(3), v, 1)
        self.assertEqual((n, t, l), (-12.0, 10.0, -3.0))
        self.assertEqual(n + t, np.cross(p, v[:3]) @ axis)
        np.testing.assert_array_equal(
            split(axis, np.zeros(3), p, np.eye(3), v, -1), [-n, -t, -l]
        )

    def test_no_hidden_moment(self):
        axis = np.array([0.0, 0.0, 1.0])
        self.assertEqual(
            split(axis, np.ones(3), np.ones(3), np.eye(3), np.ones(6), 1), (0, 0, 0)
        )

    def test_hand_vs_other_support(self):
        M = np.array([[1.0, 1.0]])
        # Muscle + hand = 1, hand + other = 1.
        J = np.zeros((7, 2))
        J[0, 0] = 1
        J[1, :] = 1
        b = np.r_[1.0, np.zeros(5)]
        x, F, _ = squeeze(M, np.ones(1), J, b, 1)
        np.testing.assert_allclose(F, [0.0, 1.0], atol=1e-7)
        np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-7)
        _, old, _ = effort(M, np.ones(1), J, b)
        self.assertGreater(old[0], 0.99)
        with self.assertRaises(ValueError):
            squeeze(M, np.ones(1), J, b, 2)

    def test_nonzero_normal_minimum(self):
        M = np.array([[1.0]])
        A = np.zeros((7, 2))
        A[0, 0] = 1
        A[1, :] = 1
        x, F, _ = squeeze(M, np.array([1.5]), A, np.r_[1.0, np.zeros(5)], 1)
        np.testing.assert_allclose(F, [0.5, 0.5], atol=1e-7)
        self.assertAlmostEqual(x[0], 1.0)
        with self.assertRaises(ValueError):
            squeeze(M, np.array([2.5]), A, np.r_[1.0, np.zeros(5)], 1)

    def test_only_two_excitations(self):
        names = ["RI5", "RI5_left"] + list(map(str, range(426)))
        u = np.full(428, 0.35)
        for x in (0, 1):
            np.testing.assert_array_equal(pulse(names, u, x), np.r_[x, x, u[2:]])
        self.assertTrue((u == 0.35).all())
        with self.assertRaises(ValueError):
            pulse(names, u, 2)
