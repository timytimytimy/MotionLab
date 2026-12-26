import unittest

import numpy as np
from squat_distill import Fade, simulate
from web_inverse import advance, invert, recruit
from web_search import proposals


class InverseTests(unittest.TestCase):
    def test_activation_inverse_is_stateful(self):
        params = np.tile([0.01, 0.04, 0.0], (416, 1))
        x = np.linspace(0.03, 0.97, 416)
        u = x[::-1].copy()
        target = advance(x, u, params, [])
        inferred, predicted = invert(x, target, params, [])
        np.testing.assert_allclose(inferred, u, atol=0.00007)
        np.testing.assert_allclose(predicted, target, atol=0.0001)
        self.assertGreater(abs(inferred - predicted).max(), 0.1)

    def test_reaction_is_separate_from_muscle(self):
        matrix = np.zeros((7, 4))
        matrix[6, 0] = 2
        matrix[0, 1] = 1
        matrix[1, 2:] = [1, -1]
        target = np.array([20, -3, 0, 0, 0, 0, 1.0])
        u, load, error = recruit(matrix, target, np.array([0.5]))
        self.assertAlmostEqual(u[0], 0.5, places=5)
        self.assertTrue((load >= -1e-6).all())
        np.testing.assert_allclose(matrix @ np.r_[u, load] + error, target, atol=1e-6)

    def test_seed_provenance(self):
        seed = np.random.default_rng(3).random((20, 438))
        aux = seed[:11, ::-1]
        w = np.zeros((4, 4))
        np.testing.assert_array_equal(proposals(seed, None)(w), seed)
        np.testing.assert_array_equal(proposals(seed, aux)(w)[:11], aux)
        w[:, 0] = 1
        np.testing.assert_allclose(proposals(seed, aux)(w), seed)

    def test_invalid_labels_rejected_before_reset(self):
        for u in [np.empty((0, 438)), np.zeros((1, 416)), np.full((2, 438), np.nan)]:
            with self.assertRaises(ValueError):
                simulate(None, u, None)

    def test_no_reference_after_first_update(self):
        fade = Fade(80)
        v = np.array([fade() for _ in range(160)])
        self.assertEqual(v[0], 1)
        self.assertTrue((np.diff(v[:80]) < 0).all())
        self.assertTrue((v[79:] == 0).all())
