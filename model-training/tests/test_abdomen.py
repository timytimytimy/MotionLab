"""Only run model tests when the byte-pinned OpenSim reference is present."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(p)
    for p in ("mujoco", "musclemimic_models", "clarabel", "scipy")
)
if READY:
    import mujoco as mj
    from abdomen import inspect, mapped, reference
    from floor_grip import model, run
    from muscle_qp import allocate
    from spine_load import evaluate


@unittest.skipUnless(READY, "install requirements-abdomen.txt")
class Control(unittest.TestCase):
    def test_saturated(self):
        a = allocate(np.eye(3), np.array([2.0, -1.0, 0.5]), np.array([0.0, 0.0, 0.5]))
        np.testing.assert_allclose(a, [1, 0, 0.5], atol=1e-5)

    def test_free_wrist(self):
        m = model(wrist=True)
        self.assertEqual(m.nv, 29)
        row = run(m)
        self.assertGreater(row["min_tail_plate_mm"], 0)
        self.assertAlmostEqual(row["mean_hand_N"], 49.05, delta=0.1)
        self.assertGreater(max(abs(r[5]) for r in row["trace"]), 0.1)


@unittest.skipUnless(
    READY and importlib.util.find_spec("opensim") and os.environ.get("LUMBAR_OSIM"),
    "set LUMBAR_OSIM and install OpenSim",
)
class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference(Path(os.environ["LUMBAR_OSIM"]))

    def test_transfer(self):
        with mapped(self.ref, "stock") as m:
            stock = inspect(m, self.ref)
            force = m.actuator_gainprm[:, 2].copy()
            self.assertTrue(all(x["slack_m"] < 0 for x in stock))
        with mapped(self.ref) as m:
            np.testing.assert_array_equal(force, m.actuator_gainprm[:, 2])
            for a, b in zip(stock, inspect(m, self.ref), strict=True):
                self.assertAlmostEqual(a["length_m"], b["length_m"])
                self.assertGreater(b["slack_m"], 0)
                if b["deg"] == 0:
                    self.assertAlmostEqual(
                        b["passive_N"] / b["fmax_N"], b["donor_N"] / b["donor_fmax_N"]
                    )
        self.assertIsNone(mj.get_mjcb_act_bias())

    def test_uncoupled(self):
        with mapped(self.ref) as m:
            r = evaluate(m, 2, 0, thoracolumbar=True, online=True)
            self.assertEqual(r["result"], "held")
            self.assertLess(r["peak_constraint_Nm"], 1e-8)
            self.assertLess(r["max_static_residual"], 0.01)
            self.assertLess(r["initial"]["deficit_Nm"], 0)
