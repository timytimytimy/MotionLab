"""The recovery screen must reject a bounce, unilateral motion and reset tails."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from motionlab.experiments.studies.recovery.recovery import (
    STEPS,
    WINDOWS,
    assess_path,
    priority,
    schedule,
)
from motionlab.experiments.studies.recovery.recovery_plot import _aggregate


class RecoveryChecks(unittest.TestCase):
    def setUp(self):
        self.root = SimpleNamespace(
            start={"goal": 60}, depth=24, start_knee=np.array([8.0, 12.0])
        )
        self.trace = np.ones((STEPS, 9))
        self.trace[:, 1] = np.r_[np.linspace(25, 63, 24), np.linspace(62, 49, 40)]
        self.trace[:, 2] = 20
        self.trace[:, 3:5] = self.trace[:, 1, None] / 2

    def measure(self, states):
        return assess_path(self.root, states, np.ones(STEPS))

    def test_valid_lift_and_bounce(self):
        good = self.measure(self.trace)
        self.assertEqual(good["qualified"], 1)
        self.assertEqual(good["rise_mm"], 11)
        for loc, value in [
            ((-1, 2), -1),
            ((-11, 1), 48),
            ((-1, 4), 33),
            ((23, 1), 76),
            ((-1, 1), 56),
        ]:
            trace = self.trace.copy()
            trace[loc] = value
            bad = self.measure(trace)
            self.assertEqual(bad["qualified"], 0)
            self.assertGreater(priority(good, 60), priority(bad, 60))

    def test_padding_after_termination_is_invisible(self):
        self.trace[16, 0] = 0
        self.trace[17:, 1] = 9000
        score = self.measure(self.trace)
        self.assertEqual(score["valid_steps"], 16)
        self.assertEqual(score["delta_sq"], 16)
        self.assertLess(score["peak_mm"], 60)
        self.assertFalse(score["qualified"])
        self.trace[0, 0] = 0
        self.assertEqual(self.measure(self.trace)["peak_mm"], self.root.depth)

    def test_same_initial_squared_budget_and_unassisted_tail(self):
        initial = torch.zeros(354)
        for windows in WINDOWS.values():
            shifts = torch.ones(2, len(windows), 354) / np.sqrt(len(windows))
            perturbation = schedule(initial, shifts, windows)
            self.assertTrue(torch.all(perturbation[-20:] == 0))
            self.assertEqual(perturbation.square().sum(), 2 * 8 * 354)

    def test_incomplete_search_not_reported_as_matched(self):
        item = {
            "arm": "single",
            "seed": 7,
            "goal_mm": 60,
            "level": 40,
            "generation": 1,
            "candidate": 0,
            "valid_steps": 2,
            "qualified": False,
            "reached": False,
        }
        with self.assertRaisesRegex(ValueError, "incomplete"):
            _aggregate([item])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _aggregate([item, item])
