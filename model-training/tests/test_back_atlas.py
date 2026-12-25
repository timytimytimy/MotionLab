import unittest

import numpy as np
from back_atlas import align, first


class Geometry(unittest.TestCase):
    def test_slope(self):
        # x=y, so the support distance on x-y is sqrt(2)*radius.
        t = np.array([[[-3.0, -3, 0], [3, 3, 1], [6, 0, 0]]])
        self.assertAlmostEqual(first(t, 0, 2)[0], -2 * np.sqrt(2))
        self.assertIsNone(first(t, 6, 2))
        with self.assertRaises(ValueError):
            first(t + [0, 0, 1200], 0, 2)

    def test_horizontal(self):
        t = np.array([[[0.0, 1, 0], [-4, 1, 2], [6, 1, 1]]])
        self.assertEqual(first(t, 1, 2), (-6, 2))
        self.assertEqual(first(t, 3, 2), (-4, 2))

    def test_held_out(self):
        a = np.random.default_rng(42).normal(size=(12, 3))
        b = a @ np.array([[0, -2, 0], [2, 0, 0], [0, 0, 2]]) + [1, 2, 3]
        R, t = align(a[::2], b[::2])
        np.testing.assert_allclose(a[1::2] @ R + t, b[1::2])
        R, _ = align(a, b * [-1, 1, 1], False)
        self.assertAlmostEqual(np.linalg.det(R), 1)
