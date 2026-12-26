"""Integration checks for the optional single-normal contact study."""

import json
import os
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "native Gym")
class Contact(unittest.TestCase):
    def test_active_checkpoint(self):
        from rib_native import RibTrial
        from squat_env import SquatEnv

        e = RibTrial()
        control = SquatEnv()
        try:
            e.reset(seed=7)
            zeros = np.zeros(438)
            for _ in range(6):
                out = e.step(zeros)
                self.assertTrue(out[-1]["valid_transition"])
            self.assertGreater(len(e.surface.rows), 0)
            self.assertGreater(max(x[3] for x in e.surface.rows), 0)
            self.assertLess(e.surface.max_error, 1e-8)
            snap = json.loads(json.dumps(e.checkpoint()))
            with self.assertRaises(ValueError):
                control.reset(options={"checkpoint": snap})
            pos = len(e.surface.rows)
            first = e.step(zeros)
            rows = e.surface.rows[pos:]
            self.assertTrue(rows)
            self.assertTrue(first[-1]["valid_transition"])
            e.reset(options={"checkpoint": snap})
            again = e.step(zeros)
            np.testing.assert_array_equal(first[0], again[0])
            self.assertEqual(first[1:], again[1:])
            self.assertEqual(rows, e.surface.rows)
            self.assertGreater(min(e.session.clock.gaps), 0)
        finally:
            control.close()
            e.close()


class Work(unittest.TestCase):
    def test_unilateral_gradient_and_work(self):
        from rib_elastic import CLEARANCE, K_N_M, Elastic, potential

        g = 0.003
        h = 1.0e-7
        m = CLEARANCE["r"]
        self.assertEqual(potential(m + 0.001, m), (0, 0))
        slope = (potential(g + h, m)[0] - potential(g - h, m)[0]) / (2 * h)
        self.assertAlmostEqual(-slope, potential(g, m)[1], places=7)
        diag = Elastic(None)
        diag.history = [([0.01, g], [0, potential(g, m)[1]])]
        w = diag.work([10, 3.1])
        self.assertAlmostEqual(w["defect_J"], 0.5 * K_N_M * 1.0e-8, places=12)

    def test_trace(self):
        from pathlib import Path

        from rib_review import review

        path = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v145"
        records = review(path)
        self.assertEqual([r["completed_stand"] for r in records], [False, True, True])
