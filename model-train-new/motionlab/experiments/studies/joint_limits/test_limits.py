"""Isolated checks for joint limits."""

import unittest

import numpy as np

from motionlab.experiments.studies.joint_limits.limit_audit import excursion


class JointEvents(unittest.TestCase):
    def test_duration_peak_and_complete_recovery(self):
        q = np.zeros((8, 2))
        q[1, 0] = -np.deg2rad(0.003)
        q[2, 0] = -np.deg2rad(0.27)
        q[3, 1] = np.deg2rad(1.1)
        a = excursion(q, np.zeros(2), np.full(2, np.deg2rad(1)))
        self.assertEqual(a[:3], (1, 0, "min"))
        self.assertAlmostEqual(a[3], 0.003)
        self.assertEqual(a[4], 3)
        self.assertAlmostEqual(a[5], 0.27)
