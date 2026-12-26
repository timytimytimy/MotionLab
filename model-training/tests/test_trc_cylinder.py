import unittest

import numpy as np
from trc_cylinder import shortest


class Cylinder(unittest.TestCase):
    def test_tangent_and_chord(self):
        for y in (1.0, 2.0):
            p = np.array([[-2, y, 0], [2, y, 3]])
            self.assertAlmostEqual(shortest(p, 1), 5.0)

    def test_arc_and_axial(self):
        p = np.array([[-2.0, 0, 0], [2.0, 0, 2]])
        expected = np.hypot(2 * np.sqrt(3) + np.pi / 3, 2.0)
        for pts in [p, p[::-1]]:
            self.assertAlmostEqual(shortest(pts, 1), expected)

    def test_reject_inside(self):
        for x in (0.0, 0.999, np.nan, np.inf):
            with self.assertRaises(ValueError):
                shortest(np.array([[x, 0, 0], [2.0, 0, 0]]), 1)
