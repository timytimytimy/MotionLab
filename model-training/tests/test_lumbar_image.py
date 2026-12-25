import os
import unittest
from pathlib import Path

import numpy as np
from body_session import Session
from lumbar_image import install_image, mapped


class Image(unittest.TestCase):
    def test_domain(self):
        v = mapped({"x": 0.25}, {"a": ("x", -0.5)}, {"x": [-1, 2]})
        np.testing.assert_array_equal(v["a"], [-1, 0.5])
        np.testing.assert_array_equal(v["x"], [-0.25, 0.5])
        with self.assertRaises(ValueError):
            mapped({"x": 0.25}, {"a": ("z", -0.5)}, {"x": [-1, 2]})
        with self.assertRaises(ValueError):
            Session(None, None, 1, 1, lumbar_image=True)

    @unittest.skipUnless(os.getenv("TSM_DIR"), "donors")
    def test_sweep(self):
        import copy

        from lumbar_limits import check, models

        folder = Path(os.environ["TSM_DIR"])
        a, _ = models(folder)
        b = copy.copy(a)
        b.m = copy.copy(a.m)
        install_image(b.m, folder)
        np.testing.assert_array_equal(a.m.jnt_limited, b.m.jnt_limited)
        np.testing.assert_array_equal(a.m.eq_data, b.m.eq_data)
        rows = list(check(folder, (a, b)))
        self.assertEqual(len(rows), 240)
        self.assertLess(max(r["max_pos_mm"] for r in rows), 1e-8)
        self.assertLess(max(r["max_rot_deg"] for r in rows), 1e-8)
        self.assertEqual(
            sum(r["limits"] > 0 for r in rows if r["mode"] == "current"), 40
        )
        self.assertFalse(
            [
                r
                for r in rows
                if r["mode"] == "source" and r["limits"] and r["step"] < 20
            ]
        )
