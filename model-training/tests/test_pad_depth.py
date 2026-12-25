import unittest

import numpy as np
from pad_depth import bound, classify, measure
from probe_mp import fixture


class TestBounds(unittest.TestCase):
    def test_face_no_vertex_in_disk(self):
        # z = 4+x, unit disk entirely inside this face
        tri = np.array([[[-4.0, -4, 0], [4, -4, 8], [0, 4, 4]]])
        self.assertTrue(2.95 < bound(tri, 1, 3) <= 3)
        with self.assertRaises(ValueError):
            bound(tri, 1, -1)

    def test_ambiguous(self):
        self.assertEqual(classify(3, 2, 4), "unresolved")
        self.assertEqual(classify(1, 2, 4), "clear")
        self.assertEqual(classify(5, 2, 4), "beyond")
        with self.assertRaises(ValueError):
            classify(5, 2, float("inf"))

    def test_mesh(self):
        m = fixture(False, True)
        for k in range(2, 6):
            low, axis, high = measure(m, k)
            self.assertTrue(0 < low <= high <= axis)
            self.assertLess(high - low, 0.01)
