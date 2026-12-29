"""Diagnostic masks cannot promote unobserved returns to strict physical successes."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from motionlab.tasks.tracking_rules import imitation

from .entry import History, audit_history, commands, first_event
from .entry_results import (
    archive,
    compare_prefix,
    knee_peaks,
    paired_scores,
    support_parts,
)
from .run import close


class EntryAudit(unittest.TestCase):
    def test_effort_component_matches_real_reward(self):
        cmd = torch.stack([torch.zeros(354), torch.linspace(0.0, 1.0, 354)]).double()
        points = torch.zeros(2, 8, 3, dtype=torch.double)
        goal = SimpleNamespace(points=points, velocity=points)
        state = torch.zeros(2, 7, dtype=torch.double)
        state[:, 3] = 1.0
        scores = imitation(goal, goal, state, cmd)
        records = [
            {
                "initial": "zero",
                "slot": "0",
                "probe": name,
                "first_score": float(scores[i]),
                "mean_excitation": float(cmd[i].mean()),
                "rms_to_screen": float((cmd[i] - cmd[1]).square().mean().sqrt()),
            }
            for i, name in enumerate(("off", "screen"))
        ]
        parts = list(support_parts(records, records))
        self.assertEqual([r["first_other_terms"] for r in parts], [0.9, 0.9])
        self.assertEqual(parts[0]["first_effort_term"], 0.1)

    def test_knee_peak_is_not_whole_body_or_bilateral_average(self):
        trace = [
            {
                "slot": "3",
                "initial": "zero",
                "ms": ms,
                "left_deg": 1,
                "right_deg": 0.5,
                "min_margin_deg": -5,
            }
            for ms in range(2, 43, 2)
        ]
        trace[11]["left_deg"] = -2
        trace[12]["right_deg"] = -3
        trace[-1]["right_deg"] = -4
        self.assertEqual(knee_peaks(trace), {("3", "zero"): 3.0})
        for invalid in (trace[1:], trace + trace[:1]):
            with self.assertRaises(ValueError):
                knee_peaks(invalid)

    def test_scores_compare_same_subject_and_policy_without_cut_totals(self):
        base = {
            "frame": "0",
            "step": "3",
            "slot": "4",
            "ticks": "8",
            "strict_ticks": "2",
            "truncated": "False",
            "first_score": "0.3",
            "reward_sum": "0.6",
        }
        win = {**base, "strict_ticks": "4", "first_score": "0.5", "reward_sum": "0.55"}
        data = [
            base,
            win,
            {**win, "truncated": "True"},
            {**base, "slot": "5"},
            {**base, "step": "4"},
            {**base, "frame": "1"},
        ]
        results = list(paired_scores(data))
        self.assertEqual(len(results), 3)
        self.assertEqual(
            [
                results[0][k]
                for k in (
                    "first_pairs",
                    "better_first",
                    "complete_pairs",
                    "higher_total",
                )
            ],
            [2, 2, 1, 0],
        )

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


class StudyContinuation(unittest.TestCase):
    def test_archive_keeps_first_panel_and_never_replaces_it(self):
        with (
            TemporaryDirectory() as root,
            patch(compare_prefix.__module__ + ".INPUTS", {}),
        ):
            run = Path(root) / "rebuild"
            prev = Path(root) / "previous"
            prev.mkdir()
            destination = run / "entry20"
            destination.mkdir(parents=True)
            (destination / "audit.json").write_text(
                json.dumps({"runs": [{"stamp": "reviewed"}]})
            )
            (run / "summary.json").write_text(
                json.dumps({"verified": True, "decisions": 40960, "policy": "reviewed"})
            )
            (run / "curve.jsonl").write_text("{}\n")
            for name in (
                "evaluation.csv",
                "config.json",
                "qualification.csv",
                *(f"attempts-{i:06}.csv" for i in range(1, 21)),
            ):
                for folder in (run, prev):
                    (folder / name).write_text("original")
            (run / "attempts-000014.csv").write_text("different")
            with self.assertRaisesRegex(ValueError, "Baseline mismatch"):
                archive(run, prev)
            (run / "attempts-000014.csv").write_text("original")
            archive(run, prev)
            self.assertFalse((run / "evaluation.csv").exists())
            (run / "evaluation.csv").write_text("new evaluation")
            self.assertEqual(compare_prefix(run, prev)["decisions"], 40960)
            with self.assertRaises(ValueError):
                archive(run, prev)
            self.assertEqual((destination / "evaluation.csv").read_text(), "original")
            self.assertEqual((run / "evaluation.csv").read_text(), "new evaluation")

    def test_short_run_cannot_be_retired_as_completed_extension(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "summary.json").write_text(
                json.dumps({"updates": 20, "decisions": 40960, "evaluations": [{}]})
            )
            (root / "rolling.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete pilot"):
                close(root, "test", expected_updates=100)
            self.assertFalse((root / "decision.json").exists())
