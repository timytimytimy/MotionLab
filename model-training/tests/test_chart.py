import importlib.util
import os
import sys
import unittest
from pathlib import Path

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
class ChartTests(unittest.TestCase):
    def test_release(self):
        from chart_check import validate

        rows = list(validate(folder))
        self.assertEqual(len(rows), 18)
        for r in rows:
            self.assertLess(r["rot_error"], 1e-10)
            self.assertLess(r["pos_m"], 1e-10)
            if r["deg"] > 0:
                self.assertEqual(r["rank"], 8)
                self.assertGreater(r["min_sigma"], 0.01)

    @unittest.skipUnless(os.environ.get("DN_PROBE"), "CPU probe")
    def test_digit(self):
        from digit_budget import report

        axes, _, modes = report(folder, os.environ["DN_PROBE"])
        self.assertEqual(len(axes), 40)
        self.assertLess(max(a["isolated_gap"] for a in axes), 1e-7)
        for row in modes:
            if row["mode"] == "all":
                self.assertEqual(row["rank"], 20)
                self.assertGreater(row["bound_Nm"], 0.1)
                self.assertAlmostEqual(row["residual_Nm"], row["bound_Nm"], places=6)
