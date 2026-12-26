import unittest

import numpy as np
from web_calibration import angles, unit


class CalibrationTest(unittest.TestCase):
    def test_foot_pitch_and_thigh_relative_to_pelvis(self):
        body = np.zeros((1, 2, 6, 3))
        body[0, :, 0, 1] = [0.10, -0.10]
        body[0, :, 0, 2] = 1
        body[0, :, 1] = body[0, :, 0] + [0.3, 0, -0.3]
        body[0, :, 2] = body[0, :, 1] - [0.2, 0, 0.2]
        body[0, :, 4] = [1, 0, -np.tan(np.deg2rad(10))]
        markers = np.zeros((1, 2, 7, 3))
        markers[0, :, 0, 0] = 1
        expected = np.array([[[45, -10, 35, 45]] * 2])
        np.testing.assert_allclose(angles(body, markers), expected)
        yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(angles(body @ yaw, markers @ yaw), expected)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            unit(np.zeros((1, 3)))
