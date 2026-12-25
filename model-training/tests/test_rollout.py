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
class RolloutTests(unittest.TestCase):
    def test_branch(self):
        from path_switch import switches

        hits = [
            r
            for r in switches(folder)
            if r["width"] == 1e-8 and abs(r["arm_step_mm"]) > 10
        ]
        self.assertEqual(sorted(r["name"] for r in hits), ["IL_L2_l", "IL_L2_r"])

    def test_lift(self):
        from hand_allocation import Exact, test

        r = test(Exact(folder), "r", 10, 1, True, True)
        self.assertGreater(r["min_tail_plate_mm"], 80)
        self.assertLess(r["max_ground_N"], 0.1)
        self.assertAlmostEqual(r["mean_hand_N"], 98.1, delta=0.1)
        self.assertLess(r["peak_contact_mm"], 0.01)
        self.assertTrue(any(x["status"] == "joint_deficit" for x in r["log"]))

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_vector(self):
        from dn_case import Case

        c = Case(folder, os.environ["DN_PROBE"])
        q = np.zeros(80)
        q[[3, 64, 72]] = 1
        L, _ = c.eval(q)

        def step(a):
            return c.step(L, c.t["lopt"], a, 0.001)

        np.testing.assert_allclose(step(0.3), step(np.full(416, 0.3)))
        a = np.linspace(0.1, 0.8, 416)
        result = step(a)
        for i in [0, 70, 415]:
            np.testing.assert_allclose(result[:, i], step(a[i])[:, i])
        for bad in [np.ones(415), np.full(416, 1.1), np.nan]:
            self.assertRaises(ValueError, step, bad)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_reduced_contact(self):
        from body_rollout import Body

        body = Body(folder, os.environ["DN_PROBE"], True)
        r = body.run(0.5, True, False, steps_ms=15, activation_mode="recruited")
        self.assertLess(r["new_error"], r["seed_error"])
        self.assertLess(r["power_error_W"], 1e-8)
        self.assertGreater(r["trace"][-1][2], 100)
        self.assertEqual(r["duration_ms"], 15)
