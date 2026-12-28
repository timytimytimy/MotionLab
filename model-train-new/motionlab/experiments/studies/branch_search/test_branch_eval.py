import unittest

import numpy as np

from motionlab.experiments.studies.branch_search.branch_eval import analyze


class BranchEvalTests(unittest.TestCase):
    def test_paired_entry(self):
        slower = np.cumsum([12] * 5 + [8] * 5 + [100])
        x = analyze(slower, np.zeros((11, 2)), 100)
        self.assertEqual((x["reached"], x["braked"], x["entry_ms"]), (1, 1, 100))
        self.assertEqual(x["entry_down_mm_s"], 800)
        self.assertEqual(x["slowing_mm_s"], 400)
        y = analyze(np.cumsum([8] * 5 + [12] * 5), np.zeros((10, 2)), 100)
        self.assertEqual(y["braked"], 0)
        self.assertEqual(y["slowing_mm_s"], -400)

    def test_overshoot_and_truncated_frames(self):
        for depths in ([], [115, 108, 100], [81, 75]):
            x = analyze(np.array(depths), np.zeros((len(depths), 2)), 100)
            self.assertEqual(x["turned"], 0)
            self.assertIsNone(x["before_mm_s"])

    def test_first_turn_and_followup(self):
        depth = np.arange(90, 66, -1)
        knees = np.stack((depth, depth), axis=1)
        x = analyze(depth, knees, 100)
        self.assertEqual(
            (x["turn_ms"], x["observed_200"], x["continued_200"]), (40, 1, 1)
        )
        y = analyze(depth[:-1], knees[:-1], 100)
        self.assertEqual(
            (y["turned"], y["observed_200"], y["continued_200"]), (1, 0, 0)
        )
        knees[-1, 1] = 87
        z = analyze(depth, knees, 100)
        self.assertEqual((z["observed_200"], z["continued_200"]), (1, 0))
        knees[:, 1] = 87
        self.assertEqual(analyze(depth, knees, 100)["turned"], 0)
