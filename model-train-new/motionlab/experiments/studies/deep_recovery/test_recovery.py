"""Isolated checks for deep recovery."""

import unittest

from motionlab.experiments.studies.deep_recovery.deep_recovery import setting


class FullSequenceTest(unittest.TestCase):
    def test_recovery_study_requires_every_rep_below_parallel(self):
        valid = {"pass": 1, "hips_below_knees": 1, "goal_mm": 400}
        self.assertEqual(setting([valid, valid]), {"width": 384, "joint_code": True})
        for k in valid:
            with self.assertRaises(ValueError):
                setting([valid, {**valid, k: 0}])
