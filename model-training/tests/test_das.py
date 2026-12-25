import os
import unittest
from pathlib import Path

path = Path(os.environ.get("MECHANICS_DIR", ".")) / "das3.osim"


@unittest.skipUnless(path.exists(), "DAS3 donor")
class Tests(unittest.TestCase):
    def test_jacobians(self):
        from das_work import verify

        rows = list(verify(path))
        self.assertEqual(len(rows), 12)
        self.assertLess(max(x["work_error_Nm"] for x in rows), 1e-5)

    def test_bracket(self):
        from das_capacity import Source, bracket

        s = Source(path)
        v = bracket(s)
        self.assertGreater(v["lower_m"], 0.0174)
        self.assertLess(v["upper_m"], s.geometry(s.base)[-1])

    def test_mobility(self):
        from das_source import Source, audit

        rows = list(audit(Source(path)))
        self.assertEqual(len(rows), 72)
        for x in rows:
            self.assertEqual(x["blade_rank"], 2 - x["normals"])

    def test_force(self):
        from das_capacity import Source, capacity

        rows = list(capacity(Source(path)))
        self.assertEqual(len(rows), 48)
        self.assertTrue(
            all(r["negative_gains"] == 0 and r["fd_arm_mm"] < 1e-5 for r in rows)
        )
