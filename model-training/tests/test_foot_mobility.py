import unittest

import numpy as np
from foot_mobility import audit, response


class FootMobility(unittest.TestCase):
    def test_point_mass(self):
        np.testing.assert_allclose(response(np.eye(3) * 2, np.eye(3)), np.eye(3) * 0.5)

    def test_massless(self):
        with self.assertRaises(np.linalg.LinAlgError):
            response(np.zeros((3, 3)), np.eye(3))

    def test_foot(self):
        rows = list(audit())
        self.assertEqual(len(rows), 96)
        for group in zip(*(rows[i : i + 24] for i in range(0, 96, 24)), strict=True):
            for key in ["pad", "side", "toe_deg", "x_m", "y_m", "z_m"]:
                self.assertEqual(len({r[key] for r in group}), 1)
            for key in ["normal_kg", "x_kg", "y_kg"]:
                host, floor, rotor, both = [r[key] for r in group]
                self.assertGreater(both, 0)
                self.assertLessEqual(max(floor, rotor), host + 1e-10)
                self.assertLessEqual(both, min(floor, rotor) + 1e-10)
