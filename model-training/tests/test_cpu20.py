import os
import unittest
from pathlib import Path

import numpy as np


class Interface(unittest.TestCase):
    def test_inventory(self):
        from kit_version import FLIPS

        self.assertEqual(len(FLIPS), 2)
        self.assertTrue(all(n.endswith("_l") for n in FLIPS))

    @unittest.skipUnless(os.getenv("KIT_OLD_DIR"), "needs old wheels")
    def test_releases(self):
        from kit_version import OLD, fixture, read_release

        m = fixture(False).compile()
        for i, key in enumerate(OLD):
            path = next(Path(os.environ["KIT_OLD_DIR"]).glob(f"*1.0.{4 + i}-*.whl"))
            new, old = read_release(path, key, m)
            self.assertTrue(
                np.all(new["knee_angle_rotation3_l"] == -old["knee_angle_rotation3_l"])
            )
            with self.assertRaises(ValueError):
                read_release(path, "", m)

    @unittest.skipUnless(os.getenv("KIT_DEV_FILES"), "private files")
    def test_paired(self):
        from w0_imagine import compare

        files = os.environ["KIT_DEV_FILES"].split(os.pathsep)
        with self.assertRaises(ValueError):
            list(compare(os.environ["W0_WEIGHTS"], files + files))
        rows = list(compare(os.environ["W0_WEIGHTS"], files))
        self.assertEqual([x["step"] for x in rows], [1, 5, 10, 20, 50, 100])
        for x in rows:
            self.assertTrue(np.isfinite(x["paired_mean_mm"]))
            self.assertEqual(x["unexcited"]["max_activation"], 0.0)
            self.assertGreater(x["physical"]["max_activation"], 0.0)
        self.assertLess(
            rows[-1]["physical"]["mean_mm"], rows[-1]["unexcited"]["mean_mm"]
        )
