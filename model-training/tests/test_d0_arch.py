import unittest
import numpy as np
from d0_arch import predict, Rotation


class TestArch(unittest.TestCase):
    def test_rigid(self):
        rng = np.random.default_rng(95)
        source = rng.normal(size=(6, 3))
        X = np.tile(source, (60, 1, 1))
        X[50:] = source @ Rotation.random(
            10, random_state=rng
        ).as_matrix() + rng.normal(size=(10, 1, 3))
        p, R, e = predict(X[:, :3], X[:, 3:])
        np.testing.assert_allclose(p, X[:, 3:], atol=1e-12)
        np.testing.assert_allclose(e, 0, atol=1e-12)
        X[50:, -1, 2] += 0.01
        moved = predict(X[:, :3], X[:, 3:])[0]
        np.testing.assert_allclose(X[50:, -1, 2] - moved[50:, -1, 2], 0.01, atol=1e-12)
