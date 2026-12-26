"""Rejected contact must not be consumed as a learning or recovery sample."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from balance_review import load
from rib_ablate import split
from rib_backward import DiscreteTrial, PredictedIntersection
from rib_event_review import check_event, review
from rib_witness import bracket
from squat_env import SquatEnv

PUBLIC = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v150"


class Rejection(unittest.TestCase):
    def test_reports(self):
        review(PUBLIC)
        x = load(PUBLIC, "witness")["free0.25"]
        y = load(PUBLIC, "free0.25.replay")
        with self.assertRaises(ValueError):
            check_event(dict(x, strict_pairs=0), y)
        with self.assertRaises(ValueError):
            check_event(x, dict(y, valid_transition=True))
        with self.assertRaises(ValueError):
            check_event(dict(x, step=x["step"] + 1), y)
        with self.assertRaises(ValueError):
            check_event(dict(x, contact_fraction=[0.1, 0.1000002]), y)

    def test_accepted_prefix(self):
        e = DiscreteTrial()
        e.done = False
        e.elapsed = 7
        prior = np.arange(10)
        e.boundary_obs = prior.copy()
        e.session.clock = SimpleNamespace(steps=142, gaps=[0.32, 0.006])
        e.surface = SimpleNamespace(history=[], audit=Mock())

        def veto(*args):
            e.surface.history.extend([1, 2])
            raise PredictedIntersection([0.00032, 0.000006], [0.00031, 0.0])

        with patch.object(SquatEnv, "step", veto):
            out, r, end, cut, info = e.step(None)
        np.testing.assert_array_equal(prior, out)
        self.assertTrue(e.done and end and not cut and r == -5)
        self.assertFalse(info["valid_transition"] or info["success"])
        self.assertEqual(info["observation_at_ms"], 70)
        self.assertEqual(info["failure"]["rejected_step"], 143)
        self.assertEqual(info["failure"]["candidate_gap_mm"], [0.31, 0.0])
        e.surface.audit.assert_called_once_with([0.32, 0.006], 2)
        with self.assertRaises(RuntimeError):
            e.step(None)

    def test_physics_rejection_is_not_a_fall(self):
        e = DiscreteTrial()
        e.enable_end_stops()
        e.done = False
        e.elapsed = 0
        e.boundary_obs = np.zeros(10)
        e.session.clock = SimpleNamespace(steps=0)
        e.surface = SimpleNamespace(history=[])
        with patch.object(
            SquatEnv, "step", side_effect=PredictedIntersection([0.001], [-0.001])
        ):
            _, reward, end, cut, info = e.step(None)
        self.assertEqual(
            (reward, end, cut, info["valid_transition"]), (0.0, False, True, False)
        )

    def test_unresolved_geometry_is_censored(self):
        from trc_reduced import ContactConvergenceError

        e = DiscreteTrial()
        e.enable_contact()
        e.done = False
        e.elapsed = 3
        e.boundary_obs = np.zeros(10)
        e.session.clock = SimpleNamespace(steps=60, gaps=[0.02, 0.5])
        e.surface = SimpleNamespace(history=[])
        with patch.object(
            SquatEnv,
            "step",
            side_effect=ContactConvergenceError("contact geometry did not converge"),
        ):
            _, reward, end, cut, info = e.step(None)
        self.assertEqual(
            (reward, end, cut, info["valid_transition"]), (0.0, False, True, False)
        )
        self.assertIsNone(info["failure"]["candidate_gap_mm"])
        self.assertEqual(info["failure"]["last_gap_mm"], [0.02, 0.5])

    def test_no_other_exceptions_swallowed(self):
        e = DiscreteTrial()
        e.surface = SimpleNamespace(history=[])
        with (
            patch.object(
                SquatEnv,
                "step",
                side_effect=ValueError("nonfinite predicted shoulder gap"),
            ),
            self.assertRaisesRegex(ValueError, "nonfinite"),
        ):
            e.step(None)

    def test_probe(self):
        a, b = bracket(lambda f: f >= 0.333)
        self.assertTrue(a < 0.333 <= b)
        for constant in [True, False]:
            with self.assertRaises(ValueError):
                bracket(lambda f, c=constant: c)

    def test_contrast(self):
        x = np.arange(438) / 438
        mask = np.arange(438) < 19
        np.testing.assert_array_equal(
            split(x, mask, "omit") + split(x, mask, "only"), split(x, mask, "all")
        )
        self.assertFalse(split(x, mask, "omit")[mask].any())
        with self.assertRaises(ValueError):
            split(x, mask, "unknown")
