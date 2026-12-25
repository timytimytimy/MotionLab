import os
import unittest
from pathlib import Path

from rib_history import historical
from rib_surface import collect, report


class Components(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
    def test_components(self):
        rows = list(report(list(collect(Path(os.environ["MECHANICS_DIR"]), 8))))
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual((r["N"], r["total_parts"], r["all_open"]), (9, 36, 630))
            if r["order"] == 0:
                self.assertEqual(r["open_edges"], 0)
                self.assertAlmostEqual(r["neutral_mm"], 0.24529, places=4)
            else:
                self.assertEqual(r["open_edges"], 318)
                self.assertEqual(r["name"], "rect_abd_l")

    @unittest.skipUnless(os.getenv("OLD_RIB"), "old MyoSim mesh")
    def test_prior(self):
        rib, _ = historical(Path(os.environ["OLD_RIB"]))
        self.assertEqual(rib.n, 25)
        self.assertEqual(rib.boundary.sum(), 0)
