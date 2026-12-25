import unittest

import numpy as np
from handle_meter import halves, meter, mounted


class Handle(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
        self.n = np.array([0.0, 0.0, 1.0])

    def test_symmetric(self):
        self.assertEqual(halves(self.x, -15 * self.x, self.n), (15, 15, 0))

    def test_push(self):
        self.assertEqual(halves(self.x, -15 * self.x + 2 * self.n, self.n), (13, 17, 4))
        self.assertEqual(
            halves(self.x, -15 * self.x + 2 * self.n, -self.n), (17, 13, -4)
        )

    def test_seam(self):
        with self.assertRaises(ValueError):
            halves(self.x, -15 * self.x, np.array([1.0, 0.0, 0.0]))

    def test_mounted(self):
        m, d = mounted(30)
        self.assertEqual(m.nmocap, 1)
        self.assertEqual(m.geom("rod").size[0], 0.015)
        self.assertTrue(np.isfinite(meter(m, d, m.geom("rod").id)).all())
