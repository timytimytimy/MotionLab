import unittest

from contact_onset import probe
from indent import audit


class HandLoad(unittest.TestCase):
    def test_inverse(self):
        data = list(audit("r"))
        self.assertEqual(len(data), 96)
        self.assertLess(max(v["error_N"] for v in data), 1e-8)
        for segment in {r["segment"] for r in data}:
            values = {
                r["mode"]: r
                for r in data
                if r["segment"] == segment and r["depth_mm"] == 2
            }
            self.assertEqual(len(values), 4)
            self.assertLess(values["both"]["normal_N"], values["host"]["normal_N"])
            self.assertEqual(values["both"]["KD"], values["host"]["KD"])

    def test_onset(self):
        rows = {r["event"]: r for r in probe("r", "both", 0.25, 0.15)}
        self.assertLess(rows["depth2"]["t_ms"], rows["limit"]["t_ms"])
        self.assertEqual(rows["depth2"]["limit_J"], 0)
        self.assertLess(rows["end"]["power_err_W"], 1e-10)
        self.assertGreater(rows["end"]["peak_mm"], 22)
        self.assertLess(rows["end"]["rod_J"], 0)
        self.assertEqual(list(probe("r", "both", 0.25, 0))[-1]["peak_mm"], 0)

    def test_cross(self):
        # Failure is the expected negative control, never a release threshold.
        a, b = [
            list(probe("r", name, 0.25, 0.15))[-1] for name in ("host", "host_shape_R")
        ]
        self.assertGreater(b["peak_mm"], 10 * a["peak_mm"])
