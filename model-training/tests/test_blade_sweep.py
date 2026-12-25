import unittest
from blade_sweep import certify


class TestSweep(unittest.TestCase):
    def test_interior(self):
        def distance(z):
            return max(0.0, abs(z - 0.31) - 0.001)

        self.assertTrue(all(distance(i / 4) > 0 for i in range(5)))
        self.assertEqual(certify(0.0, 1.0, distance, lambda a, b: b - a), "hit")

    def test_uncertain(self):
        self.assertEqual(
            certify(0.0, 1.0, lambda z: 1e-14, lambda a, b: b - a, 2), "unknown"
        )

    def test_positive(self):
        self.assertEqual(
            certify(0.0, 1.0, lambda z: 0.003 + abs(z - 0.2), lambda a, b: b - a),
            "separated",
        )
