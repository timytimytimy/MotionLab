import os
import unittest
from pathlib import Path

import numpy as np
from foot_donor import audit, build
from foot_load import Bench, fascia, ligament


class TestDonor(unittest.TestCase):
    def test_slack(self):
        self.assertEqual(fascia(0.146), 0)
        self.assertLess(fascia(0.1459), 0)
        self.assertGreater(fascia(0.147), 0)

    def test_bad_source(self):
        with self.assertRaises(ValueError):
            build(Path(__file__), "r")


@unittest.skipUnless(os.getenv("FOOT_OSIM") and os.getenv("FOOT_LIG"), "foot donor")
class FootFixture(unittest.TestCase):
    def setUp(self):
        self.path = Path(os.environ["FOOT_OSIM"])

    def test_routes(self):
        for side in "rl":
            rows = list(audit(self.path, side))
            self.assertEqual(len(rows), 25)
            for row in rows:
                self.assertEqual(row["paired_mm"], 0)
                self.assertLess(row["max_dL_mm"], 0.001)
                self.assertLess(row["arm_error_mm"], 0.03)
                self.assertLess(row["mj_fd_mm"], 1e-6)

    def test_force(self):
        with ligament(Path(os.environ["FOOT_LIG"])) as table:
            for side in "rl":
                b = Bench(self.path, table, side, unilateral=True)
                self.assertIsNone(b.solve(0, 0, 0.25))
                off = b.solve(0, 200, None)
                on = b.solve(0, 200, 0.25)
                self.assertLess(on["pf_N"], off["pf_N"])
                self.assertGreater(on["fdb_N"], 0)
                self.assertGreater(abs(on["toe_fixture_Nm"]), 0)
                free = b.solve(15, 0, None)
                self.assertEqual(free["pf_N"], 0)
                self.assertTrue(np.isfinite(list(on.values())).all())
