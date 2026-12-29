"""Fast regression checks for mixed-body correction and physical holdouts."""

import unittest

import numpy as np
from motionlab.data.feedback import local_policy
from .cohort import protocol, TRAIN, BLIND, CHECK
from .identify import regularization
from .mixed import arrange


class CorrectionTest(unittest.TestCase):
    def test_identical_budget_and_noise(self):
        ids, sig = arrange(18, 6, 66301, 0.0005, 0.008)
        only, common = arrange(18, 6, 66301, 0.0005, 0.008, True)
        self.assertEqual(set(ids), set(range(18)))
        self.assertEqual(set(only), {0})
        np.testing.assert_array_equal(sig, common)
        # The validation fold always contains examples from every body.
        self.assertEqual(len(set(np.repeat(ids, 6)[::3])), 18)
        for row in sig.reshape(18, 6):
            np.testing.assert_allclose(np.sort(row), np.geomspace(0.0005, 0.008, 6))

    def test_order_of_physical_groups_does_not_erase_a_fit(self):
        rng = np.random.default_rng(9)
        inputs = rng.normal(size=(11, 12 + 6 * 7, 9))
        outputs = 0.4 * inputs + 0.13 * rng.normal(size=inputs.shape)
        data = dict(X=inputs, Y=outputs, B=rng.normal(size=(11, 2, 9)))
        order = np.r_[
            np.arange(12), np.arange(12, len(inputs[0])).reshape(7, 6)[::-1].ravel()
        ]
        reverse = dict(X=inputs[:, order], Y=outputs[:, order], B=data["B"])
        for mode in ("cv", "uncertainty"):
            reg, _ = regularization(data, 12, mode)
            reversed_reg, _ = regularization(reverse, 12, mode)
            np.testing.assert_array_equal(reg, reversed_reg)
            np.testing.assert_allclose(
                local_policy(data, ridge=reg),
                local_policy(reverse, ridge=reversed_reg),
                atol=1.0e-12,
                rtol=0,
            )
        with self.assertRaises(ValueError):
            local_policy(data, ridge=np.zeros((11, 1, 1)))

    def test_holdout_is_never_available_for_correction(self):
        for width in (450, 470):
            table = protocol(width)
            self.assertEqual(set(table), set(TRAIN + CHECK + BLIND))
            self.assertEqual(len(table["test"]), 68)
            self.assertEqual(len(table["outside"]), 36)
            self.assertEqual(len(table["interior"]), 30)
            self.assertEqual(len(table["span"]), 60)
            self.assertEqual(len(table["wings"]), 36)
            self.assertEqual(
                len(set(sum(table.values(), []))), sum(map(len, table.values()))
            )
