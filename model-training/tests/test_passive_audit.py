import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
READY = all(
    importlib.util.find_spec(m)
    for m in ["clarabel", "mujoco", "musclemimic_models", "scipy"]
)
if READY:
    from conversion_witness import witness
    from leg_transfer import cross_validate, fit_tables, lookup, sample
    from passive_audit import audit, decode
    from wrist_control import control, model, run


@unittest.skipUnless(READY, "install requirements-abdomen.txt")
class Audit(unittest.TestCase):
    def test_inverse(self):
        for offset in (-0.1, 0.0, 0.1):
            span = 0.3 * np.array([0.7, 1.3]) + offset
            np.testing.assert_allclose(
                decode(span, [0.7, 1.3]), [0.3, offset], atol=1e-14
            )
        with self.assertRaises(ValueError):
            decode([0.2, 0.4], [1, 1])

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            lookup(([0.2, 0.4], [0.1, 1]), 0.5)
        with self.assertRaises(ValueError):
            lookup(([0.2, 0.4], [0.1, 1]), 0.1)
        self.assertEqual(lookup(([0.2, 0.4], [0, 1]), 0.1), 0)

    @unittest.skipUnless(os.getenv("MYOSIM_MODELS"), "need upstream XML")
    def test_lineage(self):
        r = list(audit(Path(os.environ["MYOSIM_MODELS"])))
        self.assertEqual(len(r), 416)
        neg = [x for x in r if x["offset"] < 0]
        self.assertTrue(all(x["source_equal"] and x["base_equal"] for x in neg))
        self.assertEqual(
            [sum(x["group"] == g for x in neg) for g in ("torso", "arm", "leg")],
            [146, 12, 2],
        )
        self.assertEqual(sum(x["passive_N"] > 1e-6 for x in neg), 64)
        self.assertEqual(
            {x["name"] for x in r if x["active_range"] != x["span_range"][2:]},
            {"SUPSP", "SUPSP_left"},
        )

    @unittest.skipUnless(os.getenv("GAIT_DIR"), "need paired files")
    def test_witness(self):
        a = witness(Path(os.environ["GAIT_DIR"]))
        self.assertTrue(all(v["slack"] > 0 for v in a.values()))
        self.assertEqual(sum(v["cvt3"]["offset"] < 0 for v in a.values()), 4)

    @unittest.skipUnless(
        os.getenv("RAJ_OSIM") and importlib.util.find_spec("opensim"),
        "need OpenSim leg",
    )
    def test_holdout(self):
        data = list(sample(Path(os.environ["RAJ_OSIM"])))
        rows = list(cross_validate(data, fit_tables(data)))
        self.assertEqual(len(rows), 1000)
        self.assertTrue(all(r[2] % 30 == 15 and r[-1] is not None for r in rows))
        self.assertLess(
            sum(abs(r[4] - r[-1]) for r in rows), sum(abs(r[4] - r[-2]) for r in rows)
        )

    def test_release(self):
        m = model("r", 5, wrist=True)
        a = run(m, feedback=control(m, "r"), release=True)
        self.assertIsNotNone(a["first_unload_ms"])
        self.assertAlmostEqual(a["mean_hand_N"], 0, places=4)
