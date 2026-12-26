"""Offline replay fails closed on time, state, force and outcome mismatches."""

import unittest
from pathlib import Path

from balance_review import load
from bridge_fork import compatible
from bridge_review import branches, check_trace, interventions, review

PUBLIC = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v151"


class Bridge(unittest.TestCase):
    def test_reports(self):
        self.assertEqual(len(review(PUBLIC)), 4)

    def test_state(self):
        with self.assertRaisesRegex(ValueError, "fixture"):
            compatible({"config": ["dip"]}, None, 0.5)
        with self.assertRaisesRegex(ValueError, "source task"):
            compatible(
                {
                    "config": [
                        "bridge",
                        "stand",
                        0.5,
                        200,
                        "girdle",
                        "rib-v1",
                        "linear",
                        "rib-discrete-v1",
                    ],
                    "hash": "bad",
                    "state": {},
                },
                None,
                0.5,
            )

    def test_bad_window(self):
        a = load(PUBLIC, "closed-0.5")
        b = load(PUBLIC, "loads-closed-0.5")
        for update in ({"success": True}, {"trace": a["trace"][:-1]}, {"stop_ms": 940}):
            with self.assertRaises(ValueError):
                check_trace(dict(a, **update), b, 0.5, None)
        b["trace"][0][-1] = 1e-3
        with self.assertRaisesRegex(ValueError, "muscle"):
            check_trace(a, b, 0.5, None)

    def test_replay(self):
        f = load(PUBLIC, "fork-0.25")
        d = load(PUBLIC, "closed-0.25")
        with self.assertRaisesRegex(ValueError, "coverage"):
            branches(f[:-1], d)
        f[0]["native"]["right_mm"] += 0.002
        with self.assertRaisesRegex(ValueError, "source replay"):
            branches(f, d)

    def test_labels(self):
        x = load(PUBLIC, "swap")
        y = load(PUBLIC, "feedback")
        with self.assertRaisesRegex(ValueError, "factorial"):
            interventions(x[:-1], y)
        y["trials"][0]["valid"] = not y["trials"][0]["valid"]
        with self.assertRaisesRegex(ValueError, "feedback"):
            interventions(x, y)
