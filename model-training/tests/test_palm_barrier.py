import unittest
import numpy as np
from palm_barrier import feasible


class TestFeasible(unittest.TestCase):
    def test_illegal_start(self):
        self.assertIsNone(
            feasible(
                lambda z: z,
                lambda z: False,
                np.zeros(6),
                np.tile([-1.0, 1.0], (6, 1)),
                np.zeros(6),
            )
        )

    def test_clear(self):
        seed = np.zeros(6)
        result = feasible(
            lambda z: z - 0.1,
            lambda z: np.max(z) < 0.2,
            seed,
            np.tile([-1.0, 1.0], (6, 1)),
            seed,
        )
        np.testing.assert_allclose(result, 0.1, atol=1e-9)
