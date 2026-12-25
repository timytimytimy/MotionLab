import unittest
from dataclasses import replace

from squat_judge import Interval, Judge, Spec
from support_clock import summarize, with_support


class Support(unittest.TestCase):
    def setUp(self):
        self.top = Interval(
            (-0.4, -0.4), (0.0,) * 4, 0.0, 0.0, (True, True), True, False, True
        )
        self.opts = dict(tick=1, steps=10, min_total_N=10, min_rear_N=1)
        self.normal = [(300, 100, 0, 0, 0, 0, 0)] * 10
        self.left = dict(side="l", tick=1, n=10, **summarize(self.normal))

    def test_one_missing(self):
        for force in [(0, 0), (300, 0), (300, 0.1)]:
            judge = Judge(Spec("synthetic", 100, 0, -0.01, 0.04, 0.05, 0.1, 0.02, None))
            judge.step(self.top)
            data = self.normal.copy()
            data[4] = (*force, 0, 0, 0, 0, 0)
            right = dict(side="r", tick=1, n=10, **summarize(data))
            self.assertGreater(right["avg_N"], 250)
            self.assertEqual(right["last_rear_N"], 100)
            x = with_support(self.top, [right, self.left], **self.opts)
            self.assertEqual(x.feet, (True, False))
            event = judge.step(x, command=True)
            self.assertEqual(
                (event.status, event.reward, event.bootstrap), ("support", -5, False)
            )

    def test_veto(self):
        a = replace(self.top, feet=(False, True), physical=False)
        b = with_support(a, [self.left, dict(self.left, side="r")], **self.opts)
        self.assertEqual(a, b)
        for change in [
            {},
            {"side": "r", "tick": 2},
            {"side": "r", "n": 9},
            {"side": "r", "min_N": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                with_support(
                    self.top, [self.left, dict(self.left, **change)], **self.opts
                )
