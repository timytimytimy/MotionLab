import os
import unittest
from pathlib import Path
import numpy as np
from palm_redundancy import Arm, project


class TestRedundancy(unittest.TestCase):
    def test_exact_projection(self):
        rng = np.random.default_rng(101)
        J = rng.normal(size=(6, 12))
        target = rng.normal(size=6)
        seed = rng.normal(size=12)
        z = rng.normal(size=12)
        x = project(J, J @ z - target, z, seed, -100 * np.ones(12), 100 * np.ones(12))
        ref = seed + np.linalg.pinv(J) @ (target - J @ seed)
        np.testing.assert_allclose(x, ref, atol=1e-7)

    def test_box(self):
        J = np.array([[1.0, 1.0]])
        s = np.zeros(2)
        x = project(J, np.array([-1.0]), s, s, s, np.array([0.2, 1.0]))
        np.testing.assert_allclose(x, [0.2, 0.8], atol=1e-6)
        self.assertIsNone(project(J, np.array([-3.0]), s, s, s, np.ones(2)))

    @unittest.skipUnless(os.getenv("TSM_DIR"), "donor")
    def test_fast_wrist(self):
        for side in "rl":
            a = Arm(Path(os.environ["TSM_DIR"]), side)
            rng = np.random.default_rng(102)
            for q in rng.uniform(*np.array(a.base.bounds).T, (8, 7)):
                a.target(q)
                z = rng.uniform(*a.bounds.T)
                expected = a.err(z)
                a.p.ex.forward(a.p.d, dict(zip(a.keys, z)))
                from free_blade import Rotation, host

                x, R = host(a.p.d, a.arm)
                actual = np.r_[x - a.x, Rotation.from_matrix(a.R.T @ R).as_rotvec()]
                np.testing.assert_allclose(expected, actual, atol=1e-10)
