"""Diagnostic masks cannot promote unobserved returns to strict physical successes."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from .entry import History, audit_history, commands, first_event


class EntryAudit(unittest.TestCase):
    def test_end_is_censored_and_first_sample_is_at_two_ms(self):
        self.assertEqual(first_event([0.0, -0.01, -0.7]), (4, None, 4, 0.7))
        self.assertEqual(first_event([-0.04, 0.0, -0.8]), (2, 4, 2, 0.04))
        self.assertEqual(first_event([0.0, 0.001]), (None, None, 0, 0.0))
        with self.assertRaises(ValueError):
            first_event([float("nan")])

    def trace(self, drops, missing=None):
        margin = torch.ones(8, 1, 5, dtype=torch.double)
        margin.view(-1)[4 : 4 + len(drops)] = torch.as_tensor(drops, dtype=torch.double)
        score = torch.zeros(8, 1, 12, dtype=torch.double)
        score[:, :, 8] = margin.amin(-1)
        score[:, :, 9:11] = 1
        if missing is not None:
            score[missing, 0, 10] = 0
        x = History(
            margin, margin[..., None].expand(-1, -1, -1, 2), np.zeros((8, 1, 2)), score
        )
        with patch(
            audit_history.__module__ + ".limit_scales", return_value=(0.057, 10)
        ):
            return next(audit_history(x, None))

    def test_return_cannot_hide_peak_duration_or_loss_of_support(self):
        brief = self.trace([-0.003, -0.005])
        self.assertFalse(brief["strict40"])
        self.assertTrue(brief["first_micro"] and brief["recovery40"])
        self.assertEqual(brief["knees_back_ms"], 14)
        for case in (
            self.trace([-0.003, -2]),
            self.trace([-0.01] * 11),
            self.trace([-0.003, -0.005], 1),
        ):
            self.assertFalse(case["recovery40"])
            self.assertFalse(case["strict40"])

    def test_common_amount_and_permutation_controls(self):
        x = np.linspace(0.0, 1.0, 354) ** 2
        u = np.linspace(0.43, 0.53, 354)
        items = commands(x, u, u, 99)
        self.assertEqual(len(items), 26)
        self.assertAlmostEqual(items["net_equal"].mean(), x.mean())
        self.assertAlmostEqual(items["flat_equal"].mean(), x.mean())
        np.testing.assert_array_equal(np.sort(items["permuted0"]), x)
        np.testing.assert_allclose(items["mix10"], 0.9 * x + 0.1 * u)
        np.testing.assert_array_equal(items["net_zero"], u)
        np.testing.assert_array_equal(items["screen"], x)
