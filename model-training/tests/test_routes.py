import importlib.util
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
folder = Path(os.getenv("MECHANICS_DIR", "."))
ready = all(
    importlib.util.find_spec(m)
    for m in ["mujoco", "opensim", "musclemimic_models", "scipy", "clarabel"]
)
if ready:
    import mujoco as mj
    import numpy as np
    import opensim as osim
    from mechanics import build, setup
    from moving_routes import Routes, install, verify
    from path_inventory import inventory
    from route_limits import rectus, sweep
    from route_stance import passive
    from trunk_frames import variant


@unittest.skipUnless(ready and os.getenv("MECHANICS_DIR"), "need pinned donor set")
class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build(False)

    @unittest.skipUnless((folder / "M416.dnmodel").exists(), "need second export")
    def test_inventory(self):
        rows = list(inventory(folder))
        self.assertEqual(len(set(x["name"] for x in rows)), 416)
        for k, n in [("points", 1586), ("wraps", 262)]:
            self.assertEqual(sum(len(x[k]) for x in rows), n)
        for k, n in [
            ("moving", 34),
            ("conditional", 4),
            ("no-osim", 72),
            ("abdomen", 14),
        ]:
            self.assertEqual(sum(k in x["flags"] for x in rows), n)
        self.assertTrue(all(x["scan"]["samples"] == 1554 for x in rows))
        self.assertEqual(
            sum(any(v < 0 for v in x["scan"]["clearances"]) for x in rows), 26
        )

    def test_work(self):
        with install(self.m, Routes(self.m, folder / "mob7.osim")):
            for p in range(5):
                self.assertLess(
                    max(v for k, v in verify(self.m, None, p).items() if k != "p"), 1e-8
                )
        self.assertIsNone(mj.get_mjcb_control())

    def test_sweep(self):
        rows = [x for _, _, x in sweep(self.m, Routes(self.m, folder / "mob7.osim"))]
        self.assertEqual(len(rows), 101)
        self.assertLess(max(abs(x["moving"] - x["source"]) for x in rows), 1e-4)
        self.assertGreater(max(abs(x["native"] - x["source"]) for x in rows), 0.03)

    def test_boundary_witness(self):
        for side in "rl":
            entry, (a, b), exit_pair = list(rectus(self.m, side))
            self.assertEqual([x["nodes"] for x in entry], [2, 4])
            self.assertEqual([a["nodes"], b["nodes"]], [4, 4])
            self.assertLess(abs(a["direct"] - b["direct"]), 1e-8)
            self.assertGreater(b["length"] - a["length"], 0.21)
            self.assertGreater(exit_pair[0]["length"] - exit_pair[1]["length"], 0.21)

    def test_frame(self):
        m = variant(folder)
        self.assertEqual(m.body("Abdomen").parentid[0], m.body("sacrum").id)
        self.assertEqual(m.neq, self.m.neq)
        self.assertEqual(m.nv, self.m.nv)
        a, _ = setup(m, 0)
        b, _ = setup(self.m, 0)
        np.testing.assert_allclose(
            a.body("Abdomen").xpos, b.body("Abdomen").xpos, atol=1e-8
        )

    def test_lateral_assignment(self):
        from side_check import correct, domain, sides

        m = variant(folder)
        rows = dict(sides(m))
        self.assertEqual(
            {k for k, v in rows.items() if max(v) < 0},
            {"rect_abd_l", "rect_abd_r", "LTpT_T12_l"},
        )
        correct(m)
        self.assertTrue(all(max(v) >= 0 for k, v in sides(m)))
        for row in domain(m, folder):
            self.assertEqual(row["count"], 401)
            self.assertEqual(row["max_nodes"], 2)

    def test_passive(self):
        o = osim.Model(str(folder / "raj.osim"))
        for a in o.getMuscles():
            a.set_ignore_tendon_compliance(True)
        s = o.initSystem()
        peak = 0
        for deg in (0, 30, 60, 90, 110):
            o.getCoordinateSet().get("knee_angle_r").setValue(s, np.deg2rad(deg))
            o.realizeDynamics(s)
            for x in o.getMuscles():
                a = osim.Millard2012EquilibriumMuscle.safeDownCast(x)
                actual = a.getPassiveFiberForceAlongTendon(s) / a.getMaxIsometricForce()
                peak = max(peak, actual)
                self.assertAlmostEqual(passive(a, a.getLength(s)), actual, places=8)
        self.assertGreater(peak, 0.01)
