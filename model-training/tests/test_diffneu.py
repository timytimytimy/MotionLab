import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
folder = Path(os.environ.get("MECHANICS_DIR", "."))
ready = all(
    importlib.util.find_spec(k)
    for k in ["mujoco", "opensim", "clarabel", "musclemimic_models", "scipy"]
)
if ready:
    from clear_reach import pairs
    from dn_case import Case
    from dn_compare import measure
    from dn_fibers import pose
    from dn_sweeps import free
    from lumbar_chart import chart, restore_chart, run
    from mechanics import setup
    from side_check import correct
    from trunk_frames import variant


@unittest.skipUnless(
    ready and os.getenv("DN_PROBE") and (folder / "ch9.osim").exists(),
    "need DN_PROBE and pinned v9 files",
)
class DiffNeuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Case(folder, os.environ["DN_PROBE"])
        cls.m = variant(folder)
        correct(cls.m)
        restore_chart(cls.m, folder)

    def test_tables(self):
        c = self.c
        self.assertEqual(len(set(c.names)), 416)
        self.assertEqual(len(c.t["site_moving"]), 1616)
        self.assertEqual(sum(c.t["site_moving"]), 18)
        self.assertEqual(set(c.t["site_cdof_q"][c.t["site_moving"] > 0]), {68, 76})
        self.assertEqual(sum(c.t["rigid"]), 12)
        self.assertEqual(sum(len(x["wrap"]) for x in c.model["muscles"]), 262)
        with self.assertRaises(ValueError):
            c.eval(np.zeros(79))

    def test_direct_cpp_derivatives(self):
        for p in (0, 2, 4):
            self.assertLess(max(self.c.check(pose(self.m, self.c, p))), 1e-8)

    def test_fibers(self):
        L, _ = self.c.eval(pose(self.m, self.c, 0))
        prev = self.c.t["lopt"].copy()
        for ms in (0.001, 0.002):
            for _ in range(10):
                prev, F, R = self.c.step(L, prev, 0.3, ms)
                self.assertLess(max(abs(R)), 1e-8)
                self.assertTrue(min(F) >= 0)
        self.assertGreater(F[self.c.names.index("RI2")], 0)

    def test_motion_and_pivots(self):
        rows = list(run(folder))
        self.assertEqual(len(rows), 489)
        errors = np.array([r["errors"] for r in rows]).reshape(3, 163, 5, 2)
        self.assertGreater(errors[0, :, :, 0].max(), 40)
        self.assertGreater(errors[1, :, :, 0].max(), 1)
        self.assertLess(errors[2].max(), 1e-5)

    def test_conjugate(self):
        factors = chart(folder)[0]
        self.assertEqual(factors["flex_extension"], 0.125)
        S = np.array(list(factors.values()))
        tau = np.array([2.0, -3.0, 5.0])
        speed = np.array([-0.7, 0.04, 0.3])
        self.assertAlmostEqual((tau * S) @ speed, tau @ (S * speed))

    def test_source_geometry(self):
        rows = list(measure(self.c, self.m, folder, "leg"))
        self.assertEqual(len(rows), 400)
        self.assertTrue(np.all(np.isfinite([x["error"] for x in rows])))
        self.assertEqual(len([v for v in rows if v["name"] == "recfem_r"]), 5)

    def test_separation_and_free_belt(self):
        d, _ = setup(self.m, 0)
        self.assertEqual(len(pairs(self.m)(self.m, d)), 32)
        self.assertLess(free(folder), 1e-8)
