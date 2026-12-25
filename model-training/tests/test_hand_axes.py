import os
import unittest
from pathlib import Path

import numpy as np
from floor_grip import initial, model
from index_order import experiment
from intrinsic_map import donor
from thumb_pivot import install, pivot

folder = Path(os.getenv("MECHANICS_DIR", "donors"))


@unittest.skipUnless((folder / "ms-muscle.xml").exists(), "needs MS-Human")
class HandAxes(unittest.TestCase):
    def test_both_changes_required(self):
        r = list(experiment(folder))
        self.assertEqual(len(r), 16)
        for row in r:
            if row["case"] == "both":
                self.assertLess(row["max_mm"], 1e-10)
            else:
                self.assertGreater(row["max_mm"], 0.5)

    def test_mirror(self):
        p, gap = pivot(donor(folder)[0])
        self.assertAlmostEqual(gap, 0.00910586)
        shifts = []
        for side in ("r", "l"):
            m = model(side, 5, wrist=True)
            d = initial(m, side, 0.15)
            x = d.body("distal_thumb_" + side).xpos.copy()
            install(m, side, p)
            e = initial(m, side, 0.15)
            np.testing.assert_array_equal(e.ctrl, d.ctrl)
            np.testing.assert_array_equal(e.qpos, d.qpos)
            shifts.append(np.linalg.norm(e.body("distal_thumb_" + side).xpos - x))
            with self.assertRaises(ValueError):
                install(m, side, p)
        np.testing.assert_allclose(shifts, 0.006331003, atol=1e-9)
