import os
import unittest
from pathlib import Path

import numpy as np
from lumbar_limits import check, convert, domain, limits, models


@unittest.skipUnless(os.getenv("TSM_DIR"), "donors")
class SourceLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(os.environ["TSM_DIR"])
        cls.pair = models(cls.folder)

    def test_domain(self):
        f, dep, bounds = domain(self.folder)
        self.assertEqual((len(f), len(dep)), (3, 12))
        q = {k: float(v[0]) for k, v in bounds.items()}
        self.assertAlmostEqual(
            convert(self.folder, q)["flex_extension"], 0.125 * q["flex_extension"]
        )
        for bad in [q | {"axial_rotation": np.nan}, q | {"flex_extension": -1.3}, {}]:
            with self.assertRaises(ValueError):
                convert(self.folder, bad)
        rows = list(limits(self.folder, self.pair[0].m))
        self.assertEqual(
            sum(max(r["early_lo_deg"], r["early_hi_deg"]) > 0 for r in rows), 5
        )

    def test_open_sim_and_reaction(self):
        rows = list(check(self.folder, self.pair))
        self.assertEqual(len(rows), 240)
        self.assertLess(max(r["max_pos_mm"] for r in rows), 1e-8)
        self.assertLess(max(r["max_rot_deg"] for r in rows), 1e-8)
        affected = [r for r in rows if r["limits"]]
        self.assertEqual(len(affected), 40)
        self.assertTrue(
            all(
                r["mode"] == "current" and r["source_Nm"] * r["source_deg"] < 0
                for r in affected
            )
        )
