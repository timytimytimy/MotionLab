"""Check paired changes and the separation of first failure, suffix and task success."""

import unittest
from types import SimpleNamespace

import numpy as np

from .credit import CHANGES, options
from .credit_diagnostics import reversals
from .credit_report import count, first_ranking
from .paired import dense_options


class Pairing(unittest.TestCase):
    def test_only_the_named_choice_is_removed(self):
        base, full = options("base", 7, 20), options("full", 7, 20)
        self.assertEqual(base, dense_options())
        for name, (k, v) in CHANGES.items():
            self.assertEqual(full[full.index(k) + 1], v)
            expected = full.copy()
            i = full.index(k)
            if k in base:
                expected[i + 1] = base[base.index(k) + 1]
            else:
                del expected[i : i + 2]
            self.assertEqual(options("without-" + name, 7, 20), expected)
        self.assertEqual(options("fixed", 7, 20), full + ["--fixed-exploration-basis"])
        full[full.index("--training-score") + 1] = "continuous"
        self.assertEqual(options("continuous", 7, 20), full)

    def test_distinct_snapshots_and_poses_are_never_compared(self):
        a = dict(
            step=1,
            slot=1,
            frame=3,
            decisions="2",
            strict_ticks="4",
            first_strict_ms="50",
            first_score="0.1",
            first_gae="-0.6",
        )
        b = dict(
            a,
            strict_ticks="3",
            first_strict_ms="40",
            first_score="-0.2",
            first_gae="-0.2",
        )
        result = first_ranking(
            [a, b, dict(a, step=2), dict(b, frame=4), dict(a, slot=2)]
        )
        self.assertEqual(
            (result["pairs"], result["higher_score"], result["higher_gae"]), (1, 1, 0)
        )
        self.assertEqual(result["boundary_pairs"], 1)
        self.assertEqual(
            count([a, b]),
            dict(decisions=4, strict_whole=1, first_breach=2, after_breach=1),
        )

    def test_reverse_goal_requires_matching_reference_phase_and_com(self):
        clip = SimpleNamespace(
            com=np.array([[0.0, 0.0, h] for h in [0.1, 0.2, 0.204, 0.21, 0.1]])
        )
        starts = [
            SimpleNamespace(clip=c, step=s, phase=p)
            for c, s, p in [
                (0, 0, 0),
                (0, 1, 1),
                (0, 2, 4),
                (0, 3, 4),
                (1, 1, 1),
                (0, 1, 2),
            ]
        ]
        self.assertEqual(
            list(reversals(starts, [clip, clip])),
            [None, starts[2], starts[1], None, None, None],
        )
