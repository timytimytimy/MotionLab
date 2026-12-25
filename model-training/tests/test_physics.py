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
    def test_slide(self):
        from contact_reference import slide

        for mu in (0.3, 0.8, 1.0):
            for ms in (0.5, 1, 2):

                def state(mode):
                    return np.array(list(slide(mode, ms, mu, 1, 100)))[:, :5]

                np.testing.assert_allclose(
                    state("analytic"), state("corrected"), atol=1e-10
                )
                self.assertGreater(state("cone")[:, 1].max(), 2)

    def test_activation(self):
        from activation_probe import apply_source, model, rows

        data = list(rows(folder))
        self.assertEqual(len(data), 416)
        self.assertEqual(sum(r["group"] == "unmatched" for r in data), 72)
        m = model(folder)
        before = m.actuator_dynprm.copy()
        apply_source(m, data)
        changed = np.flatnonzero(np.any(m.actuator_dynprm != before, axis=1))
        self.assertEqual(len(changed), 20)
        self.assertRaises(ValueError, apply_source, m, data)

    def test_domains(self):
        from wrap_guard import replay, survey

        rows = [
            r for r in survey(folder) if r["in_domain"] and abs(r["arm_delta_mm"]) > 1
        ]
        self.assertEqual(sorted(r["name"] for r in rows), ["IL_L2_l", "IL_L2_r"])
        self.assertTrue(all(r["left_gap_mm"] > 0 > r["right_gap_mm"] for r in rows))
        self.assertLess(max(abs(r["donor_arm_mm"]) for r in replay(folder)), 1e-4)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_span(self):
        from shoulder_span import rows

        tests = [
            r
            for r in rows(folder, os.environ["DN_PROBE"])
            if "sternoclavicular_r3" in r["axis"]
        ]
        self.assertEqual(len(tests), 8)
        self.assertTrue(
            all(r["high"] + r["bias"] < 0 and r["positive"] == 0 for r in tests)
        )

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_ledger(self):
        from physics_probe import run

        a, _ = run(folder, os.environ["DN_PROBE"], 1, 1, 40)
        self.assertEqual(a["missed"], 0)
        self.assertLess(a["peak_error_J"], 0.03)
        self.assertGreater(a["shoulders"]["sternoclavicular_r3_r"][2], 0)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_cable_sign(self):
        from cable_span import overlay

        data = list(overlay(folder, os.environ["DN_PROBE"]))
        self.assertEqual(len(data), 40)
        self.assertLess(max(v["fd_m"] for v in data), 1e-7)
        self.assertTrue(
            all(v["added_high"] > 0 for v in data if "sternoclavicular_r3" in v["axis"])
        )
