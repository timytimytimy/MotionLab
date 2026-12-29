import unittest

import numpy as np

from motionlab.training.regression import ridge_errors


class RidgeTest(unittest.TestCase):
    def test_sufficient_statistics_same_grouped_losses(self):
        rng = np.random.default_rng(24)
        x, y = rng.normal(size=(7, 18, 6)), rng.normal(size=(7, 18, 4))
        x[:, :, -1] = x[:, :, 0]
        grid = [0.001, 0.01, 0.1, 1.0]
        test = np.array([2, 4, 7, 9])
        train = np.delete(np.arange(x.shape[1]), test)
        losses = ridge_errors(x, y, test, grid, rows=3)
        for row, penalty in zip(losses, grid, strict=True):
            a, b = x[:, train], y[:, train]
            t = a.transpose(0, 2, 1)
            expected = x[:, test] @ np.linalg.solve(t @ a + penalty * np.eye(6), t @ b)
            np.testing.assert_allclose(
                row, ((expected - y[:, test]) ** 2).sum(2), rtol=1e-10
            )
        for invalid in [[], [-1], [1, 1], [18]]:
            with self.assertRaises(ValueError):
                ridge_errors(x, y, invalid, grid)


if __name__ == "__main__":
    unittest.main()
