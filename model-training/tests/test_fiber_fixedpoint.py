import os
import unittest
from pathlib import Path

import numpy as np
from dn_case import Case
from fiber_fixedpoint import stationary
from fiber_start import balance


@unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "donor")
class Fixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = os.environ["DN_PROBE"]
        cls.case = Case(Path(os.environ["TSM_DIR"]), cls.lib)

    def test_isometric(self):
        c = self.case
        rng = np.random.default_rng(62)
        for act in (0.0, 1e-6, 0.3, 1.0):
            a = np.full(416, act)
            L = c.t["lslack"] + c.t["lopt"] * rng.uniform(0.8, 1.2, 416)
            x, f = stationary(c, L, a)
            self.assertTrue(np.isfinite(f).all())
            gap = balance(c, self.lib, L, x, a)
            free = (c.t["rigid"] == 0) & (x > c.t["lce_min"] + 1e-10)
            self.assertGreater(free.sum(), 350)
            np.testing.assert_allclose(gap[free], 0, atol=1e-6)
            for ms in (0.25, 0.5, 1.0):
                y, _, _ = c.step(L, x, a, ms * 0.001)
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)

    def test_invalid(self):
        c = self.case
        for bad in (np.nan, -0.01, 1.1):
            with self.assertRaises(ValueError):
                stationary(c, c.t["lopt"], np.full(416, bad))
