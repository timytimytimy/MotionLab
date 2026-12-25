import os
import unittest
from pathlib import Path

import numpy as np
from il_boundary import Probe, allow_both_sides, outside, rays


class TestGeometry(unittest.TestCase):
    def test_circle(self):
        x = np.array([[-2.0, 0, 0], [2.0, 0, 1.0]])
        self.assertAlmostEqual(outside(x, 1), np.hypot(2 * np.sqrt(3) + np.pi / 3, 1))
        self.assertTrue(np.isnan(outside(x, 3)))
        x[:, 1] = 2
        self.assertAlmostEqual(outside(x, 1), np.sqrt(17))


@unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
class TestSide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(os.environ["MECHANICS_DIR"])
        cls.old, cls.new = [Probe(cls.folder, x) for x in (False, True)]

    def test_long_arc(self):
        q = list(rays(self.old))[29] * 0.9372
        i = self.old.names.index("IL_L3_l")
        a, b = [p.sample(q) for p in (self.old, self.new)]
        self.assertGreater(a[1][i] - b[1][i], 0.9)
        self.assertGreater(a[3][i], 0)
        self.assertAlmostEqual(outside(b[5][i], self.new.radius[i]), b[1][i], places=9)
        self.assertEqual(
            np.count_nonzero(self.old.m.wrap_prm != self.new.m.wrap_prm), 6
        )
        with self.assertRaises(ValueError):
            allow_both_sides(self.new.m, self.folder)

    def test_remaining_discontinuity(self):
        p = self.new
        i = p.names.index("IL_L2_l")
        q = list(rays(p))[7]
        for h in (1e-6, 1e-8):
            a, b = [p.sample(q * (0.80651772 + x)) for x in (-h, h)]
            self.assertLess(b[3][i], 0)
            self.assertGreater(a[3][i], 0)
            self.assertGreater(
                abs((b[1][i] - a[1][i]) - h * ((a[2][i] + b[2][i]) @ q)), 0.00048
            )
