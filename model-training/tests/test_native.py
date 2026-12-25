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
class NativeChecks(unittest.TestCase):
    def test_slide(self):
        from native_contact import slider

        for cone in ["pyramidal", "elliptic"]:
            for ms in (0.5, 1, 2):
                track = np.array(list(slider(ms, 0.8, 1, cone)))
                self.assertLess(max(abs(track[:, 1])), 1)
                self.assertLess(abs(track[-1, 2] - 64), 2)

    def test_drive_cone(self):
        from drive_scan import isolated

        A = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, 1.0]])
        np.testing.assert_allclose(isolated(A, 0), [0, 0])
        np.testing.assert_allclose(isolated(A, 0, (-0.5, 0.5)), [1, 1])

    def test_source_geometry(self):
        from wrap_factor import factors

        data = list(factors(folder))
        self.assertEqual(len(data), 32)
        for k in (0, 16):
            self.assertEqual(data[k]["crossings"], 1)
            self.assertEqual(data[k + 15]["inside"], 301)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_bank(self):
        from shoulder_motor import assess

        rows, muscles = assess(folder, os.environ["DN_PROBE"])
        self.assertEqual(len(muscles), 80)
        self.assertLess(max(v["verify_N"] for v in muscles), 1e-4)
        for v in rows:
            if v["frac"] == 0 and "sternoclavicular_r3" in v["axis"]:
                self.assertLess(v["pos"], 1e-6)
                self.assertGreater(min(v["added_pos"], v["added_neg"]), 10)
        self.assertGreater(max(v["joint8_error_Nm"] for v in rows), 10)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_native_pair(self):
        from native_shoulder import Extra, native

        lib = os.environ["DN_PROBE"]
        old, new = [
            native(folder, lib, 1, "elliptic", 50, e) for e in [None, Extra(folder)]
        ]
        for x in old, new:
            self.assertEqual(x["trace"][-1][0], 50)
            self.assertLess(max(abs(v[2]) for v in x["trace"]), 1)
        self.assertEqual(len(new["levels"]), 20)
        name = "sternoclavicular_r3_r"
        self.assertGreater(old["limits"][name], new["limits"][name])

    def test_isolated_plate(self):
        from plate_reference import drop

        rest = drop(0, 1, True)
        impact = drop(100, 1, True)
        self.assertAlmostEqual(rest["final_mm"], impact["final_mm"], places=4)
        self.assertGreater(impact["depth_mm"], 5)
        self.assertLess(rest["depth_mm"], 1)

    @unittest.skipUnless(os.getenv("DN_PROBE"), "native fiber library")
    def test_pulse(self):
        from trunk_pulse import trial

        data = list(trial(folder, os.environ["DN_PROBE"]))
        self.assertEqual(len(data), 164)
        self.assertEqual(sum(r["host_1ms"] > 0.05 for r in data), 20)
        self.assertLess(max(r["src_0.25ms"] for r in data), 0.001)
