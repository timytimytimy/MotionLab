import os
import unittest
from pathlib import Path

import numpy as np
from blade_contact import audit as blades
from blade_contact import onset
from upper_contact import audit
from upper_gate import classify


class Surface(unittest.TestCase):
    def test_edge(self):
        v = np.array([[-0.1, -0.03, 0], [-0.1, 0.03, 0], [0.1, 0, 0]])
        self.assertAlmostEqual(onset(v, 0, False), 0.1145)
        self.assertAlmostEqual(onset(v, 0, True), 0.125)
        with self.assertRaises(ValueError):
            onset(v, 1, True)
        with self.assertRaises(ValueError):
            onset(v + [0, 0, 2], 0, False)

    def test_missing_and_contradiction(self):
        pose = {"level": 1, "elevation_deg": 30}
        a = dict(**pose, x_mm=-100, left_mm=-1, right_mm=1, face="back")
        b = [dict(**pose, onset_mm=101, side=s, face="shaft") for s in "rl"]
        self.assertEqual(classify(a, b)["status"], "inside")
        for bad in [
            b[:1],
            b[:1] * 2,
            [b[0], b[1] | {"onset_mm": 99}],
            [b[0], b[1] | {"onset_mm": np.nan}],
        ]:
            with self.assertRaises(ValueError):
                classify(a, bad)

    @unittest.skipUnless(os.getenv("TSM_DIR"), "donors")
    def test_bilateral(self):
        folder = Path(os.environ["TSM_DIR"])
        rows = list(audit(folder))
        pairs = list(blades(folder))
        self.assertEqual((len(rows), len(pairs)), (48, 48))
        for a in rows:
            self.assertLess(abs(a["residual_mm"]), 1e-8)
            self.assertLess(a["native_inset_mm"], 0)
            self.assertEqual(a["girdle_jac_norm"], 0)
            self.assertGreaterEqual(a["shoulder_margin_deg"], 0)
        for b in pairs:
            self.assertGreater(b["girdle_arm_norm_m"], 0)
            self.assertGreater(b["normal_N"], 0)
            self.assertLess(b["transmission_error"], 1e-8)
        hits = [
            classify(
                a,
                [
                    b
                    for b in pairs
                    if (b["level"], b["elevation_deg"])
                    == (a["level"], a["elevation_deg"])
                ],
            )
            for a in rows
            if a["face"] != "chest"
        ]
        self.assertEqual(sum(r["status"] == "inside" for r in hits), 9)
