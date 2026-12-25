import os
import unittest
from pathlib import Path

import numpy as np


class Shoulder(unittest.TestCase):
    def test_registration(self):
        from scapula_fit import rigid

        x = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 1.0]])
        y = x[:, [1, 2, 0]] + [1, 2, 3]
        R, t = rigid(x, y)
        np.testing.assert_allclose(x @ R.T + t, y, atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(R), 1)
        with self.assertRaises(ValueError):
            rigid(x[:2], y[:2])

    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donor")
    def test_all_direct_paths(self):
        from body_cpu import fixture
        from chain_audit import cables

        folder = Path(os.environ["MECHANICS_DIR"])
        legacy = cables(fixture(), folder)
        all_paths = cables(fixture(), folder, complete=True)
        self.assertEqual(
            set(all_paths) - set(legacy), {"probe_LevatorScapulae_" + s for s in "rl"}
        )
        self.assertEqual(len(all_paths), 22)

    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donor")
    def test_surface(self):
        from scapula_fit import Fit

        fit = Fit(Path(os.environ["MECHANICS_DIR"]))
        self.assertLess(max(fit.controls), 1e-7)
        self.assertEqual(sum(r["held"] for r in fit.rows), 5)
        for R, t in fit.maps.values():
            self.assertAlmostEqual(np.linalg.det(R), 1)

    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donor")
    def test_source_mobility(self):
        from scapula_null import Girdle, ranks

        g = Girdle(Path(os.environ["MECHANICS_DIR"]))
        a = ranks(g, g.base, 1e-5)
        self.assertEqual(a["fixed_pose"]["nullity"], 0)
        self.assertEqual(a["fixed_orientation"]["scapula_rank"], 3)
        self.assertEqual(a["fixed_center"]["scapula_rank"], 0)
