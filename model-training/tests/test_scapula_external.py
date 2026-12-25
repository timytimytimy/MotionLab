import unittest

import numpy as np
from scapula_external import arc, sample, turns
from scipy.spatial.transform import Rotation


class Orientation(unittest.TestCase):
    def test_invariant(self):
        r = Rotation.random(7, random_state=71)
        r2 = Rotation.from_euler("x", 0.61) * r * Rotation.from_euler("yz", [0.3, 0.7])
        for fn in (arc, turns):
            np.testing.assert_allclose(fn(r), fn(r2), atol=1e-10)

    def test_axes(self):
        a, b = Rotation.from_euler("x", 0.1), Rotation.from_euler("y", 0.3)
        seq = Rotation.concatenate([Rotation.identity(), a, b * a])
        self.assertAlmostEqual(turns(seq)[0], 90)
        with self.assertRaises(ValueError):
            turns(Rotation.identity(3))

    def test_abscissa(self):
        x = np.array([20, 40, 38, 70])
        r = Rotation.from_euler("z", [[0], [10], [20], [30]], degrees=True)
        a = sample(x, r, "first", np.array([30]))
        self.assertAlmostEqual(np.degrees(a.magnitude()[0]), 5)
