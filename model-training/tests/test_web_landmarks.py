import unittest

import numpy as np
from web_landmarks import project


class CameraTest(unittest.TestCase):
    def test_elevation_and_scale(self):
        p = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        np.testing.assert_allclose(
            project(p, [0, 0, 10, 2, 3]), [[12, 3], [2, -7], [2, 3]]
        )
        np.testing.assert_allclose(
            project(p, [np.pi / 2, 0, 10, 2, 3]), [[2, 3], [2, -7], [12, 3]]
        )
