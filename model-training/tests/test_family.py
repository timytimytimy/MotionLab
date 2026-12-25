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
class FamilyChecks(unittest.TestCase):
    def test_map(self):
        from collections import Counter

        from curve_map import inventory

        a = list(inventory(folder))
        self.assertEqual(len(a), 416)
        self.assertEqual(sum(r["override"] for r in a), 16)
        self.assertEqual(
            Counter(r["status"] for r in a),
            dict(different_family=18, family_only=326, no_local=72),
        )

    def test_reserve(self):
        from joint_start import reserve, solve

        A = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        lo = np.zeros(3)
        hi = np.ones(3)
        _, _, res, bound, x = solve(A, lo, hi, np.array([1.0, 0.2, 2.0]))
        self.assertAlmostEqual(bound, np.linalg.norm(res))
        y = reserve(A, np.array([1.0, 0.0, 0.2]))
        np.testing.assert_allclose(A @ y, A @ x, atol=1e-8)
        self.assertAlmostEqual(max(y), 0.5)

    @unittest.skipUnless(os.environ.get("DN_PROBE"), "CPU bridge")
    def test_replay(self):
        from family_replay import replay

        a, trace = replay(folder, os.environ["DN_PROBE"], True)
        self.assertEqual(len(a), 108)
        self.assertEqual(len(trace), 51)
        self.assertTrue(all(np.isfinite(r["peak"]) for r in a))
        self.assertLess(max(r["drift_m"] for r in a), 1e-8)
        r = {
            x["reference"]: x["peak"]
            for x in a
            if x["name"] == "EO4_r" and x["step_ms"] == 0.25
        }
        self.assertGreater(r["millard"], 1.0)
        self.assertLess(r["thelen_default"], 0.25)
