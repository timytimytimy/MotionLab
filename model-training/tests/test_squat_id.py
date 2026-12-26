import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from squat_center import center
from squat_id import DT, G, at_force, export, leg, terms
from squat_id_review import evaluate, render


class Inverse(unittest.TestCase):
    def test_clock(self):
        np.testing.assert_allclose(
            at_force(np.arange(50) * DT), np.arange(49) * DT + 0.00175
        )

    def test_known_torque(self):
        for translation in ([0.0, 0.0, 0.0], [20.0, -0.3, 9.0]):
            p = np.zeros((10, 3)) + translation
            f = np.zeros_like(p) + [0, 0, 100]
            c = p + [0.1, 0, 0]
            q = np.tile(np.eye(3), (10, 1, 1))
            F, T, H = terms(2, c, q, np.ones(3))
            J = leg([p], [(F, T, c, H)], f, np.cross(p + [0.2, 0, 0], f))
            np.testing.assert_allclose(J[0][0][:, 2], 2 * G - 100)
            np.testing.assert_allclose(J[0][1][:, 1], 20 - 0.2 * G)

    def test_spin_and_linear_acceleration(self):
        t = np.arange(200) * DT
        Q = Rotation.from_euler("y", (t * t)[:, None]).as_matrix()
        x = np.zeros((len(t), 3))
        x[:, 0] = 1.5 * t * t
        F, _, H = terms(2, x, Q, np.array([1, 2, 1]))
        np.testing.assert_allclose(H[3:-3, 1], 4, atol=1e-8)
        np.testing.assert_allclose(F[3:-3, 0], 6, atol=1e-8)

    def test_center_and_degeneracy(self):
        rng = np.random.default_rng(17)
        A, B = Rotation.random(200, random_state=rng).as_matrix().reshape(2, 100, 3, 3)
        x = rng.normal(size=(100, 3))
        u = x - A @ [0.3, 0.2, 0.1]
        v = x - B @ [0.2, 0.0, 0.1]
        a, b, _ = center((u, A, None), (v, B, None), np.arange(50))
        np.testing.assert_allclose(a, x, atol=1e-12)
        np.testing.assert_allclose(b, x, atol=1e-12)
        with self.assertRaises(ValueError):
            center((u, A, None), (v, A, None), np.arange(50))

    @unittest.skipUnless(os.environ.get("D0_GROUND"), "private S001 input")
    def test_real_inverse(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "trial"
            export(Path(os.environ["D0_GROUND"]), out)
            r, series = evaluate(out)
            self.assertFalse(r["allow_training"])
            self.assertEqual(len(series), 6)
            self.assertNotIn("/*DATA*/null", render(series))
            self.assertAlmostEqual(
                r["conditions"]["base"]["bottom_y_Nm"]["l_knee"], -73.29922, places=3
            )
            src = out / "functional.csv"
            rows = src.read_text().splitlines()
            rows[2] = rows[1]
            src.write_text("\n".join(rows))
            with self.assertRaises(AssertionError):
                evaluate(out)
