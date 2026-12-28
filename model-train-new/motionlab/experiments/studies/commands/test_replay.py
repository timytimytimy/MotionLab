"""Isolated checks for commands."""

import unittest

from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies.commands.command_replay import read_first

ROOT = PROJECT_ROOT / "runs"
WEIGHT = ROOT / "depth-rl/group-fixed/policy.pt"


class RecoveryTest(unittest.TestCase):
    @unittest.skipUnless(WEIGHT.is_file(), "private policy recordings not installed")
    def test_cannot_loop_a_single_good_recording_to_claim_three_reps(self):
        folder = WEIGHT.parent / "grid"
        if not (folder / "160.npz").exists():
            self.skipTest("recordings not installed")
        run = read_first(folder / "120.npz", 120, 3)
        self.assertEqual(len(run["metrics"]), 3 * PERIOD)
        self.assertEqual(len(run["states"]), 3 * PERIOD + 1)
        with self.assertRaises(ValueError):
            read_first(folder / "160.npz", 160, 2)
        with self.assertRaises(ValueError):
            read_first(folder / "120.npz", 120, 4)
