"""Synthetic checks for feedback comparisons. No simulator or experiment artifacts."""

import unittest

from .diagnostics import first_actions


def attempt(strict_ticks, score, **changes):
    return {
        "step": "1",
        "phase": "standing",
        "slot": "0",
        "frame": "0",
        "ticks": "12",
        "strict_ticks": str(strict_ticks),
        "first_score": str(score),
        **changes,
    }


class MatchedAttempts(unittest.TestCase):
    def test_only_group_identical_starting_states_and_frozen_policies(self):
        results = list(
            first_actions(
                [
                    attempt(1, 0.3),
                    attempt(2, 0.5),
                    attempt(4, 0.5),
                    attempt(5, 0.7, step="2"),
                    attempt(5, 0.7, slot="3"),
                    attempt(5, 0.7, frame="1"),
                ]
            )
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0],
            {
                "phase": "standing",
                "repeated_groups": 1,
                "different_windows": 1,
                "mixed_pass40": 1,
                "pairs": 3,
                "different_pairs": 3,
                "higher_score_longer": 2,
                "score_ties": 1,
            },
        )

    def test_first_decision_does_not_get_credit_for_later_survival(self):
        result = next(first_actions([attempt(4, 0.8), attempt(9, 0.9)]))
        self.assertEqual(result["different_pairs"], 0)
        self.assertEqual(result["mixed_pass40"], 0)

    def test_early_hard_stop_must_not_share_the_same_target_time(self):
        with self.assertRaisesRegex(ValueError, "Partial first action"):
            list(first_actions([attempt(0, 0.7, ticks="1")]))
