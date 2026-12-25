import os
import unittest
from pathlib import Path

import numpy as np
from arm_domain import NAMES, Pair, series
from arm_source_check import details


@unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Pair(Path(os.environ["MECHANICS_DIR"]), False)
        cls.paths = list(series(cls.p, 16))

    def test_cache(self):
        p = self.p
        q = self.paths[14][13]
        p.source(q)
        a = p.muscles[NAMES.index("LAT1")]
        L = a.getLength(p.s)
        gap, name, _, _, after = details(a, p.s)
        self.assertEqual(name, "LAT_TMAJhh")
        self.assertGreater(gap, 0.90)
        self.assertLess(after, 1e-12)
        self.assertEqual(L, a.getLength(p.s))

    def test_biceps(self):
        p = self.p
        a, b = [p.sample(q)[0] for q in self.paths[12][5:7]]
        k = NAMES.index("BIClong")
        self.assertGreater(abs(a[0, k] - b[0, k]), 0.035)
        self.assertLess(abs(a[2, k] - b[2, k]), 0.005)
        np.testing.assert_allclose(a[0], a[1], atol=1e-9)

    def test_invalid_is_visible(self):
        data = np.array([self.p.source(q) for path in self.paths for q in path])
        self.assertEqual(sum(~np.isfinite(data[:, NAMES.index("DELT3")])), 2)
        self.assertEqual(sum(~np.isfinite(data[:, NAMES.index("PECM1")])), 2)
