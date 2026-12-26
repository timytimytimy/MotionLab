"""Regression coverage for recovery control and matched trace verification."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from balance_review import load
from dip_policy import Dip
from recovery_control import Recovery
from recovery_inputs import encode
from recovery_review import ORIGINAL, REQUIRED, check, course, inputs, paired, review
from recovery_states import matches

PUBLIC = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v152"


class RecoveryTest(unittest.TestCase):
    def test_archives(self):
        self.assertEqual(set(review(PUBLIC)), REQUIRED | ORIGINAL)

    def test_courses(self):
        rows = course(PUBLIC / "course")
        self.assertEqual([r[0] for r in rows], [0, -3, -6, 6])

    def test_observations(self):
        y = encode(np.arange(9, dtype=np.float32), 0.04, 1.0, 10.0, 0.4, 0.04, 0.0)
        self.assertEqual(y.shape, (11,))
        np.testing.assert_array_equal(
            y[[0, 1, 2, 6, 7, 8, 9, 10]], [0, 1, 2, 6, 7, 8, 1, 0]
        )
        with self.assertRaises(ValueError):
            encode(np.ones(9), 0.0, 1.0, 10.0, 0.4, 0.04, 0.0)
        self.assertEqual(Dip({}).observation_space.shape, (9,))
        self.assertEqual(
            Dip({"observation_layout": "balance-v1"}).observation_space.shape, (11,)
        )
        with self.assertRaises(ValueError):
            Dip({"observation_layout": "unknown"})
        d = load(PUBLIC, "inputs")
        with self.assertRaisesRegex(ValueError, "input scales"):
            inputs(dict(d, scaled_vx=0), load(PUBLIC, "states")["cases"])

    def test_intervention_only_after_depth(self):
        e = Recovery({})
        e.body = SimpleNamespace(bottom=False)
        e.ctrl = Mock()
        with patch.object(Dip, "distribute", return_value=17):
            self.assertEqual(e.distribute(np.ones(2)), 17)
            e.ctrl.allocate.assert_not_called()
            self.assertEqual(e.extra, [0] * 4)
        e.body.bottom = True
        e.ctrl = None
        with self.assertRaisesRegex(ValueError, "monitor"):
            e.distribute(np.zeros(2))

    def test_reject_stale_feedback(self):
        e = Recovery({})
        e.ctrl = object()
        with patch.object(Dip, "reset", return_value=(None, {})):
            e.reset()
        self.assertIsNone(e.ctrl)

    def test_matched(self):
        x = np.zeros((5, 6))
        x[2:, -4] = 1
        y = x.copy()
        y[3, 1] = 0.5
        self.assertEqual(matches(x, y), 2)
        with self.assertRaisesRegex(ValueError, "intervention"):
            matches(x, x)
        y[2, 1] = 0.1
        with self.assertRaises(AssertionError):
            matches(x, y)

    def test_pair_rejects_early_change(self):
        a = load(PUBLIC, "states")["cases"]
        orig = a["dip-original-0.5-20"]
        other = a["dip-ankle-0.5-20"]
        paired(other, orig)
        other["trace"][30][5] += 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            paired(other, orig)

    def test_push_and_recovery(self):
        k = "dip-ankle-0.5-20"
        f = load(PUBLIC, "loads-" + k)
        s = load(PUBLIC, "states")["cases"][k]
        for j, col in ((20, 26), (10, 25), (2, 33), (4, 9), (15, 27), (32, 0)):
            d = load(PUBLIC, k)
            d["trace"][j][col] += 0.1
            with self.assertRaises(ValueError):
                check(k, d, f, s)
        d = load(PUBLIC, k)
        self.assertTrue(d["success"])
        f["trace"][42][-1] = 1
        with self.assertRaisesRegex(ValueError, "muscle"):
            check(k, d, f, s)
