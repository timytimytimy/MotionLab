import unittest

import numpy as np
from body_session import Live, Session
from excitation import integrate_activation


class TestIntegration(unittest.TestCase):
    def test_exact_affine_decay(self):
        x = np.array([0.01, 0.5, 0.99])
        target = 1 - (1 - x) * np.exp(-0.1)

        def rhs(v):
            return 100 * (1 - v)

        err = abs(integrate_activation(x, 0.001, rhs, "rk4") - target)
        self.assertLess(err.max(), 1e-7)
        self.assertGreater(
            abs(integrate_activation(x, 0.001, rhs, "euler") - target).max(), 0.004
        )

    def test_order(self):
        def error(n):
            x = 0.1
            for _ in range(n):
                x = integrate_activation(x, 1 / n, lambda y: y * y, "rk4")
            return abs(1 / 9 - x)

        self.assertGreater(error(2) / error(4), 14)

    def test_bad_method(self):
        with self.assertRaises(ValueError):
            Session(None, None, 1, 1, method="other")

    def test_force_sampling(self):
        class MockDrive:
            def __init__(self):
                self.tick = 0

            def advance(self, k, x, *, command, method):
                if k != self.tick or method != "rk4":
                    raise ValueError("clock")
                self.tick += 1
                return x + command

        for method, expected in [("left_half", 0), ("split", 1)]:
            live = Live(None, 1, method)
            live.subcycles = 2
            live.drive = MockDrive()
            live.accept(1)
            x = 0
            for k in range(10):
                mid = live.begin(k, x)
                self.assertEqual(mid, 2 * k + expected)
                x = live.advance(k, mid)
                self.assertEqual(x, 2 * k + 2)
