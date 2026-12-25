import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
folder = Path(os.environ.get("MECHANICS_DIR", "."))
ready = (
    all(
        importlib.util.find_spec(k)
        for k in ("mujoco", "opensim", "musclemimic_models", "scipy", "clarabel")
    )
    and (folder / "ch9.osim").exists()
)


@unittest.skipUnless(ready, "CPU donor bundle")
class PhysicsChecks(unittest.TestCase):
    def test_impact(self):
        from impact_probe import impact

        for ms in [1, 0.5, 0.25]:
            row, a = impact(100, ms)
            self.assertLess(row["momentum_error_Ns"], 1e-8)
            self.assertGreater(row["continued_mm"], row["first_mm"])
            self.assertAlmostEqual(
                row["peak_mm"], row["first_mm"] + row["continued_mm"]
            )
            self.assertTrue(np.isfinite(a).all())

    def test_ac(self):
        from scapula_reference import scan

        data = list(scan(folder))
        self.assertEqual(len(data), 48)
        for r in data:
            self.assertEqual(r["rank"], 3)
            self.assertLess(r["closure_work"], 1e-10)
            self.assertLess(r["fd_arm_mm"], 1e-4)
            if r["mode"] == "closed":
                self.assertLess(r["actual_Nm"], 0.001)
            if r["mode"] == "removed":
                self.assertGreater(r["actual_Nm"], 3.0)

    def test_cylinder(self):
        from cylinder_scan import scan

        data = list(scan(folder))
        self.assertEqual(len(data), 6)
        for r in data:
            self.assertGreater(r["inside"], 0)
            self.assertEqual(r["inside_direct"], r["inside"])

    @unittest.skipUnless(os.environ.get("DN_PROBE"), "rebuild CPU bridge")
    def test_laws(self):
        from law_probe import audit

        data = {r["name"]: r for r in audit(folder, os.environ["DN_PROBE"])}
        self.assertEqual(len(data), 164)
        r = data["EO4_r"]
        self.assertAlmostEqual(r["fiber"], 1.621126, places=5)
        self.assertGreater(r["dn_passive"] - r["os_passive"], 0.39)
