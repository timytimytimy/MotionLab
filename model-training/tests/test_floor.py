"""Independent geometric, load path and equilibrium regression gates."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(n) for n in ("mujoco", "musclemimic_models", "scipy")
)
if READY:
    import spine_load
    from body_cpu import fixture

    if importlib.util.find_spec("clarabel"):
        import floor_grip


@unittest.skipUnless(
    READY and importlib.util.find_spec("clarabel"), "install requirements-floor.txt"
)
class FloorTest(unittest.TestCase):
    def test_floor(self):
        m = floor_grip.model()
        d = floor_grip.initial(m, "r", 0.15)
        self.assertEqual(m.neq, 0)
        self.assertAlmostEqual(m.body("load").mass[0], 5.0)
        self.assertAlmostEqual(d.qpos[-5], 0.1)
        self.assertAlmostEqual(floor_grip.lift(2.0), 0.1)
        before = m.geom_friction.copy()
        gain = m.actuator_gainprm.copy()
        passive = floor_grip.run(m, level=0)
        self.assertAlmostEqual(passive["mean_hand_N"], 0, delta=0.1)
        self.assertLess(passive["min_tail_plate_mm"], 1)
        soft = floor_grip.run(m, hard=False)
        hard = floor_grip.run(m)
        self.assertGreater(soft["peak_contact_mm"], 1)
        self.assertGreater(hard["min_tail_plate_mm"], 50)
        self.assertLess(hard["max_ground_N"], 1e-5)
        self.assertAlmostEqual(hard["mean_hand_N"], 49.05, delta=0.1)
        self.assertLess(hard["max_balance_error_N"], 1e-4)
        self.assertLess(hard["peak_contact_mm"], 0.01)
        self.assertGreater(hard["capsule_min_gap_mm"], -0.01)
        np.testing.assert_array_equal(m.geom_friction, before)
        np.testing.assert_array_equal(m.actuator_gainprm, gain)


@unittest.skipUnless(READY, "install requirements-body.txt")
class SpineTest(unittest.TestCase):
    def test_motion_budget(self):
        s = fixture()
        spine_load.mobilize(s)
        ref = {
            e.name1: e.data[:5].copy()
            for e in s.equalities
            if e.name1.startswith("L1_L2_")
        }
        spine_load.distribute(s)
        eq = {e.name1: e for e in s.equalities}
        for name, c in ref.items():
            a, b = eq[name], eq[name.replace("L1_L2", "T12_L1")]
            self.assertEqual(a.name2, b.name2)
            self.assertGreater(b.data[1], 0)
            np.testing.assert_allclose(a.data[:5] + b.data[:5], c)

    def test_residual_not_hidden(self):
        r = spine_load.evaluate(spine_load.build(True), 2, 0)
        self.assertEqual(r["result"], "held")
        self.assertLess(r["max_static_residual"], 0.01)
        self.assertGreater(r["initial"]["deficit_Nm"], 30)
        self.assertGreater(r["peak_constraint_Nm"], 30)
