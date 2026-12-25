import unittest

import numpy as np
from bone_rod import certificate, sdf


class Bone(unittest.TestCase):
    def test_cap(self):
        p = np.array([[0, 0, 0], [0, 0, 4], [4, 0, 0], [4, 0, 6], [1, 0, 3]], float)
        np.testing.assert_allclose(sdf(p, 1, 2), [-1, 2, 3, 5, 1])
        self.assertEqual(certificate(p[1:2], 1, 2), (2, 2))

    def test_triangle(self):
        p = np.array([[-2, -1, 0], [2, -1, 0], [0, 3, 0]], float)
        d, b = certificate(p, 1, 5)
        self.assertGreater(d, 0)
        self.assertLessEqual(b, 0)
        d, b = certificate(p + [5, 0, 0], 1, 5)
        self.assertGreater(b, 0)
        self.assertLessEqual(b, d + 1e-12)

    def test_fuzz(self):
        rng = np.random.default_rng(44)
        for _ in range(100):
            p = rng.normal(size=(8, 3)) + rng.normal(size=3)
            d, b = certificate(p, 1, 5)
            self.assertAlmostEqual(d, sdf(p, 1, 5).min())
            if b > 0:
                samples = rng.dirichlet(np.ones(len(p)), 100) @ p
                self.assertGreaterEqual(sdf(samples, 1, 5).min() + 1e-12, b)

    def test_gate(self):
        import csv
        from pathlib import Path

        from bone_rod import gate
        from squat_judge import Interval, Judge, Spec

        ref = Interval(
            (-0.4, -0.4), (0.0,) * 4, 0.0, 0.0, (True, True), True, False, True
        )
        path = Path(__file__).resolve().parents[1] / "handbook/cpu-v44"
        for side in "rl":
            with (path / ("bone_" + side + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            for mode in ("host", "shape", "no_rotor", "both"):
                for ms in (0.25, 0.5, 1.0):
                    status, x = gate(ref, rows, side, mode, ms)
                    if mode == "both":
                        self.assertEqual(status, "intersection")
                        judge = Judge(
                            Spec(
                                "synthetic", 100, 0, -0.01, 0.04, 0.05, 0.1, 0.02, None
                            )
                        )
                        event = judge.step(x)
                        self.assertEqual(
                            (event.status, event.reward), ("invalid", None)
                        )
                    else:
                        self.assertEqual((status, x), ("separated", ref))
            rows[0]["plane_min_mm"] = "0"
            self.assertEqual(gate(ref, rows, side, "host", 0.25)[0], "unknown")
            with self.assertRaises(ValueError):
                gate(ref, rows[1:], side, "host", 0.25)
