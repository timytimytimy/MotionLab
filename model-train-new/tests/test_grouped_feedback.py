import unittest
import numpy as np
from motionlab.training.grouped_response import grouped_response, deleted_errors


class GroupedRegression(unittest.TestCase):
    def test_no_self_exposure(self):
        order = np.array([0, 1, 1, 2, 3, 3, 2, 4, 4, 4])
        rng = np.random.default_rng(171)
        x = rng.normal(size=(len(order), 4))
        y = rng.normal(size=(len(order), 6))
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        grid = np.array([0.001, 0.1, 10.0])
        residual = deleted_errors(u, s**2 / (s**2 + grid[:, None]), y, order)
        for i, p in enumerate(grid):
            for k in set(order):
                mask = order != k
                coef = np.linalg.solve(
                    x[mask].T @ x[mask] + p * np.eye(x.shape[1]), x[mask].T @ y[mask]
                )
                np.testing.assert_allclose(
                    residual[i, ~mask], y[~mask] - x[~mask] @ coef, atol=1.0e-11
                )

    def test_duplicates_cannot_win_as_independent_bodies(self):
        x = np.eye(8)
        self.assertEqual(grouped_response(x, x, np.arange(8) % 2)[1], 0)
        self.assertEqual(grouped_response(x[:0], x[:0], np.zeros(0))[1], 0)
        rng = np.random.default_rng(7)
        a = rng.normal(size=(36, 5))
        b = a @ rng.normal(size=(5, 6))
        g = np.arange(len(a))
        w, _ = grouped_response(a, b, g)
        re = lambda v: np.repeat(v, 3, axis=0)
        copy, _ = grouped_response(re(a), re(b), re(g))
        np.testing.assert_allclose(copy, w, atol=1.0e-10)
