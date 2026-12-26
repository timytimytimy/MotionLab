import unittest
from unittest.mock import patch

import numpy as np
from high_knee import ONSET, PEAK, arc, check_model, hertz, scale
from web_plan import solve


class HighKneeTest(unittest.TestCase):
    def test_internal_potential(self):
        self.assertEqual(hertz(-0.01, 80), (0, 0))
        x = scale(ONSET) - scale(PEAK)
        self.assertAlmostEqual(hertz(x, 80)[0], 80.0)
        for c in np.linspace(0.0001, x):
            force, _ = hertz(c, 80)
            numerical = (hertz(c + 1e-8, 80)[1] - hertz(c - 1e-8, 80)[1]) / 2e-8
            self.assertAlmostEqual(force, numerical, places=6)

    def test_arc_continuation(self):
        q = np.arange(41) * 0.03
        p = np.column_stack([np.cos(q), np.sin(q)]) * 0.03 + [0.2, -0.3]
        np.testing.assert_allclose(arc(p[:21]), p[21:], atol=1e-10)

    @patch.dict("os.environ", {"MOTIONLAB_KNEE_2023": "example"})
    def test_incompatible_replay(self):
        with self.assertRaises(ValueError):
            check_model({})

    def test_soft_contact_margin(self):
        # A predicted load u-0.8 < 0 contributes a unilateral squared cost.
        a = np.ones((1, 1))
        margin = np.array([[-0.8, 1.0]])
        np.testing.assert_allclose(
            solve(a, np.zeros(1), np.zeros(1), 1, margin), [0.8 / 3], atol=1e-6
        )
        np.testing.assert_allclose(
            solve(a, np.ones(1), np.ones(1), 1, margin), [1], atol=1e-4
        )
