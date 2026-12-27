import unittest

import numpy as np
from web_landmarks import folding, project


class CameraTest(unittest.TestCase):
    def test_projected_flexion(self):
        p = np.zeros((7, 2))
        p[4] = [0, -1]
        for knee, angle in [([0, 1], 0), ([1, 0], 90), ([-1, -1], 135)]:
            p[1] = knee
            self.assertAlmostEqual(folding(p), angle)

    def test_elevation_and_scale(self):
        p = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        np.testing.assert_allclose(
            project(p, [0, 0, 10, 2, 3]), [[12, 3], [2, -7], [2, 3]]
        )
        np.testing.assert_allclose(
            project(p, [np.pi / 2, 0, 10, 2, 3]), [[2, 3], [2, -7], [12, 3]]
        )
