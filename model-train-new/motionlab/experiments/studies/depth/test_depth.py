"""First crossing, no extra sinking at the bottom and physical budget checks."""

import unittest
from types import SimpleNamespace

import numpy as np

from motionlab.experiments.studies._shared.branches import outcomes
from motionlab.experiments.studies._shared.depth_search import DepthSearch


class DepthTests(unittest.TestCase):
    def test_immediate_turn_can_start_at_exact_goal(self):
        root = SimpleNamespace(
            start={"goal": 100.0},
            depth=100.0,
            speed=130.0,
            start_knee=np.array([26.0, 25.0]),
        )
        trial = np.zeros((32, 4, 6))
        trial[:, :, 0] = 1
        trial[:, :, 1] = np.linspace(99.0, 87.0, 32)[:, None]
        trial[:, :, 2] = -30
        trial[:, :, 3:5] = [24.0, 22.0]
        trial[:, 1, 3] = 28.0
        trial[-1, 2, 0] = 0
        trial[3, 3, 1] = 116.0
        records = outcomes(root, trial)
        self.assertEqual(records[0]["peak_mm"], 100.0)
        self.assertEqual([r["turn"] for r in records], [True, False, False, False])
        self.assertEqual([r["brake"] for r in records], [True, False, False, False])

    def test_accelerating_then_returning_to_entry_speed_does_not_count(self):
        root = SimpleNamespace(
            start={"goal": 100.0}, depth=30.0, speed=150.0, start_knee=np.ones(2)
        )
        trial = np.ones((32, 1, 6))
        trial[:, 0, 1] = np.linspace(32.0, 80.0, 32)
        trial[:, 0, 2] = 150.0
        trial[7, 0, 2] = 400.0
        self.assertFalse(outcomes(root, trial)[0]["brake"])

    def test_missing_levels_are_reported_and_budget_conserved(self):
        s = DepthSearch.__new__(DepthSearch)
        s.mode = "layer"
        s.fork = SimpleNamespace()
        s.sampler = np.random.default_rng(8)
        s.descent = SimpleNamespace(
            roots={8: [s.fork], 20: [s.fork], 60: [s.fork], 100: []},
            coverage=[],
            scan=lambda _: None,
        )
        budget = 500
        requested = []
        chosen = []
        for j in range(1, 6):
            budget += 20 * s.prepare(None, j) + 320
            requested.append(s.log["requested"])
            chosen.append(s.log["level"])
        self.assertEqual(sorted(requested), [20, 40, 60, 80, 100])
        self.assertEqual(set(chosen), {20, 60})
        self.assertEqual(budget, 6400)
        s.descent.roots = {8: [s.fork]}
        self.assertEqual(500 + 20 * sum(s.prepare(None, j) for j in range(6, 11)), 6400)
        self.assertIsNone(s.log["level"])
