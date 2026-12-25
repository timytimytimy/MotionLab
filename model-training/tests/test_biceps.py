import os
import unittest
from pathlib import Path

import numpy as np
from arm_domain import Pair, series
from biceps_branch import sample
from biceps_mesh import compare, partition
from biceps_sphere import shortest, survey


class Biceps(unittest.TestCase):
    def test_tangent(self):
        a, b = np.array([1.0, 1.0, 0.0]), np.array([1.0, -1.0, 0.0])
        self.assertAlmostEqual(shortest(a, b, 1.0), 2)
        b = np.array([-1.0, 0.0, 1.0])
        true = shortest(a, b, 1.0)
        pts = partition(a, b, 1.0, 1e-5)
        approx = sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
        self.assertLess(abs(approx - true), 1e-5)
        with self.assertRaises(ValueError):
            shortest(a, b, 2.0)

    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
    def test_isolate(self):
        for keys in [(), ("elbow",), ("shoulder",)]:
            p = Pair(Path(os.environ["MECHANICS_DIR"]), False, biceps_skip=keys)
            x, y = list(series(p, 13))[-1][5:7]
            jump = abs(sample(p, y) - sample(p, x))
            if "shoulder" in keys:
                self.assertLess(max(jump), 0.003)
            else:
                self.assertGreater(min(jump), 0.04)

    @unittest.skipUnless(os.getenv("MECHANICS_DIR"), "donors")
    def test_source(self):
        folder = Path(os.environ["MECHANICS_DIR"])
        r = list(survey(folder, False, 2))
        self.assertLess(r[0]["arc_error_mm"], 1e-8)
        self.assertEqual(r[1]["endpoint_inside"], 4)
        self.assertEqual(
            sum(r["arc25"] for r in compare(folder, 1) if r["mode"] == "host"), 42
        )
