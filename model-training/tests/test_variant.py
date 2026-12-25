"""CPU regressions, including negative controls. No donor needed for CI."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(n) for n in ("mujoco", "musclemimic_models", "scipy")
)
if READY:
    from body_cpu import compile_body
    from body_variant import build, fixed_humerus, lat_reference, shoulders, spinal
    from grip_jig import jig, trial
    from knee_paths import blend, compare
    from verify_variant import lat_rows


@unittest.skipUnless(READY, "install requirements-body.txt")
class VariantTest(unittest.TestCase):
    def test_length_conversion(self):
        m = compile_body()
        before = lat_rows(m)
        lat_reference(m)
        for orig, new in zip(before, lat_rows(m), strict=True):
            self.assertLess(orig["max_normalized"], 0)
            self.assertEqual(orig["active_poses"], 0)
            for k in ("lo_m", "hi_m", "peak_arm_m"):
                self.assertAlmostEqual(orig[k], new[k])
            self.assertAlmostEqual(new["slack_m"], 0.12)
            self.assertEqual(new["active_poses"], 180)

    def test_spine_and_shoulder(self):
        m = build(True)
        self.assertEqual((m.njnt, m.neq, m.nu), (116, 31, 416))
        for r in spinal(m):
            self.assertLess(r["error_m"], 1e-7)
            self.assertGreater(min(map(abs, r["active_Nm"])), 1e-5)
        for r in shoulders(m):
            self.assertAlmostEqual(r["scap_deg"], 3)
            self.assertLess(r["error_rad"], 1e-7)
        for r in fixed_humerus(m):
            self.assertLess(max(r["position_m"], r["error_rad"]), 1e-7)
            self.assertGreater(r["scap_deg"], 1)
            self.assertTrue(np.isfinite(r["basis_capacity_Nm"]).all())

    def test_free_load(self):
        m = jig("r", 1)
        self.assertLess(trial(m, "r", 2, "passive")["drop_ms"], 500)
        held = trial(m, "r", 2, "hold")
        self.assertIsNone(held["drop_ms"])
        self.assertAlmostEqual(held["tail_mean_support_N"], 9.81, delta=0.1)
        self.assertGreater(held["thumb_fraction"], 0.9)
        self.assertGreater(trial(m, "r", 2, "open")["drop_ms"], 1000)

    def test_blend(self):
        rest = np.array([[0.1, 0, 0], [0.02, 0, 0], [0, 0.04, 0], [0, 0.10, 0]])
        w = blend(rest, np.array([0, 0.4, 0]), np.zeros(3)).ravel()
        self.assertEqual((w[0], w[-1]), (0, 1))
        self.assertTrue(np.all((w[1:3] > 0.5) & (w[1:3] < 1)))

    @unittest.skipUnless(os.environ.get("SNU_DIR"), "set SNU_DIR for pinned geometry")
    def test_knee(self):
        rows = compare(Path(os.environ["SNU_DIR"]))
        self.assertEqual(len(rows), 240)
        for side in ("R", "L"):
            data = [r for r in rows if r[0] == side]
            self.assertLess(data[59][4], 0)
            self.assertGreater(data[59][5], 0)
            self.assertLess(data[114][5], 0)
            for r in data:
                self.assertLess(max(r[6:8]), 1e-7)
                self.assertAlmostEqual(sum(r[8:]), r[5])
