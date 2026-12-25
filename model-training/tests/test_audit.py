"""Regression tests for physical negatives, not anatomical acceptance."""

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
    from chain_audit import (
        cables,
        fixture,
        knee,
        lat_reference,
        mobilize,
        release,
        shoulder,
    )
    from grip_audit import duplicates, jig, run
    from grip_balance import compare


@unittest.skipUnless(READY, "install requirements-body.txt")
class AuditTest(unittest.TestCase):
    def test_rack_and_controls(self):
        m = jig("r", 5, rack=True)
        self.assertEqual(len(duplicates(m)), 1)
        before = m.geom_contype.copy()
        for clean in [False, True]:
            r = run(m, "r", 2, False, dedup=clean)
            self.assertEqual(r["drop_ms"], 424)
            np.testing.assert_array_equal(before, m.geom_contype)
        self.assertLess(run(m, "r", 2, True, "both", level=0)["drop_ms"], 400)
        bad = run(m, "r", 2, True)
        self.assertIsNone(bad["drop_ms"])
        self.assertGreater(bad["peak_mm"], 20)
        self.assertAlmostEqual(bad["tail_N"], 49.05, delta=0.1)

    def test_balance(self):
        r = compare()
        self.assertFalse(r[1]["rod_only_49N"])
        self.assertTrue(all(a["rod_only_49N"] for a in r if a["rack"]))

    @unittest.skipUnless(os.environ.get("SNU_DIR"), "set SNU_DIR")
    def test_knee_modes(self):
        rows = list(knee(Path(os.environ["SNU_DIR"])))
        self.assertEqual(
            [r["first_negative_deg"] for r in rows], [89, 101, 87, 100] * 2
        )

    @unittest.skipUnless(os.environ.get("TSM_DIR"), "set TSM_DIR")
    def test_shoulder_paths(self):
        s = fixture()
        mobilize(s)
        release(s)
        f = cables(s, Path(os.environ["TSM_DIR"]))
        m = s.compile()
        lat_reference(m)
        self.assertEqual(m.nu, 416)
        for row in shoulder(m, f):
            self.assertLess(row["fd_error_m"], 1e-7)
            self.assertGreater(np.max(row["cable_bound_Nm"]), 1)
