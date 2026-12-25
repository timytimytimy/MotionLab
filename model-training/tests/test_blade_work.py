import os
import unittest
from pathlib import Path
import numpy as np
from relative_arm import convert
from upper_direction import split
from radius_routes import unit
from radius_check import run


class TestBladeWork(unittest.TestCase):
    def test_covector(self):
        rng = np.random.default_rng(77)
        J = np.eye(10) + rng.normal(size=(10, 10)) * 0.1
        A = rng.normal(size=(10, 438))
        x, y, v = rng.normal(size=(3, 10))
        a, b, c = convert(J, A, x, y)
        np.testing.assert_allclose(v @ A, (J @ v) @ a, atol=1e-12)
        self.assertAlmostEqual(v @ (x - y), (J @ v) @ (b - c))

    def test_pull(self):
        A = np.eye(10)
        lo = np.zeros(10)
        lo[5] = 0.5
        row = list(
            split("test", [], list("abcdefghij"), A, (lo, np.ones(10)), np.zeros(10))
        )[-1]
        self.assertAlmostEqual(row["residual"], 0.5)
        self.assertEqual(row["opposing"], "f")
        self.assertEqual(row["factor"], "infeasible")
        self.assertAlmostEqual(row["ignore_floor"], 0)

    def test_tangent(self):
        with self.assertRaises(ValueError):
            unit(np.zeros(3))

    @unittest.skipUnless(os.getenv("TSM_DIR"), "MoBL")
    def test_distal(self):
        rows = list(run(Path(os.environ["TSM_DIR"]), 1))
        self.assertEqual(len(rows), 260)
        self.assertLess(max(r["fd_mm"] for r in rows), 1e-5)
        self.assertLess(max(r["speed_error"] for r in rows), 1e-10)
        self.assertEqual(len(set(r["name"] for r in rows)), 4)
        for i in range(0, len(rows), 2):
            self.assertAlmostEqual(rows[i]["new_mm"], rows[i + 1]["new_mm"], places=6)
