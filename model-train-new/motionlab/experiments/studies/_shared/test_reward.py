"""Synthetic transitions for the additive reward. No physical assets required."""

import unittest

import numpy as np

from motionlab.experiments.studies._shared.reward import reward


def sample(depth):
    depth = np.atleast_1d(np.array(depth, dtype=float))
    n = len(depth)
    return {
        "depth": depth,
        "v": np.zeros((n, 3)),
        "xy": np.zeros((n, 2)),
        "foot": np.zeros((n, 4, 2)),
        "yaw": np.zeros((n, 2)),
        "support": np.full((n, 2), 350.0),
        "knee": np.zeros((n, 2)),
    }


def step(cur, memory=None, prev=None, fail=False, goal=160.0, u=None):
    n = len(cur["depth"])
    zeros = np.zeros((n, 354))
    if memory is None:
        memory = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)
    return reward(
        cur if prev is None else prev,
        cur,
        np.full(n, goal),
        *memory,
        zeros if u is None else u,
        zeros,
        np.full(n, fail),
    )


class TestReward(unittest.TestCase):
    def test_records_are_not_farmed_and_peak_is_raw(self):
        memory = None
        terms = []
        for d in [0, 80, 40, 80, 40, 180, 0]:
            t, *memory = step(sample(d), memory)
            terms.append(t)
        self.assertAlmostEqual(sum(t["descent"][0] for t in terms), 2.5)
        self.assertAlmostEqual(sum(t["recovery"][0] for t in terms), 3)
        self.assertEqual(memory[0][0], 180)
        self.assertLess(terms[-2]["overshoot"][0], 0)
        self.assertEqual(terms[3]["descent"][0], 0)
        self.assertEqual(terms[4]["recovery"][0], 0)

    def test_hold_needs_return_and_is_reversible(self):
        t, _, _, h = step(sample(0))
        self.assertEqual(h[0], 0)
        self.assertGreater(sum(t.values())[0], 0)
        _, *memory = step(sample(160))
        total = 0.0
        for i in range(51):
            t, *memory = step(sample(0), memory)
            total += t["hold"][0]
            self.assertAlmostEqual(total, 2 * min(1, (i + 1) / 50))
        s = sample(0)
        s["v"][0, 2] = 60
        t, _, _, h = step(s, memory)
        self.assertEqual(h[0], 0)
        self.assertAlmostEqual(total + t["hold"][0], 0)

    def test_stability_costs_add_even_at_equal_depth(self):
        s = sample([150, 150])
        s["v"][1] = [35, 0, -180]
        s["xy"][1, 0] = 5
        s["foot"][1, 1, 0] = 5
        s["yaw"][1, 0] = 4
        s["support"][1] = [500, 200]
        u = np.zeros((2, 354))
        u[1] = 0.1
        t, *_ = step(s, u=u)
        for name in ["drift", "foot", "yaw", "imbalance", "effort", "smooth", "brake"]:
            self.assertLess(t[name][1], t[name][0])
        self.assertEqual(t["descent"][0], t["descent"][1])
        self.assertLess(sum(t.values())[1], sum(t.values())[0])

    def test_no_credit_on_failure_or_invalid_support(self):
        t, *_ = step(sample(160), fail=True)
        self.assertEqual(t["descent"][0], 0)
        self.assertLessEqual(sum(t.values())[0], -10)
        s = sample([160] * 3)
        s["foot"][0, 0, 1] = 30
        s["xy"][1, 0] = 30
        s["support"][2, 0] = 0
        t, *_ = step(s)
        np.testing.assert_array_equal(t["descent"], 0)
        with self.assertRaises(ValueError):
            step(s, goal=0)

    def test_braking_only_pays_for_new_progress(self):
        prev = sample(156)
        prev["v"][0, 2] = 60
        _, *memory = step(prev)
        t, *memory = step(sample(160), memory, prev=prev)
        self.assertGreater(t["brake"][0], 0)
        t, *_ = step(sample(160), memory, prev=prev)
        self.assertEqual(t["brake"][0], 0)

    def test_falling_after_deep_descent_loses_to_supported_standing(self):
        memory = None
        total = 0.0
        for depth in np.linspace(0, 180, 100):
            s = sample(depth)
            s["v"][0, 2] = -180
            terms, *memory = step(s, memory, fail=(depth == 180))
            total += sum(terms.values())[0]
        self.assertLess(total, 0)

    def test_knee_is_only_checked_at_return(self):
        s = sample([150, 150])
        s["knee"][1] = [70, 80]
        terms, *_ = step(s)
        for t in terms.values():
            self.assertEqual(t[0], t[1])
        _, *memory = step(sample(160))
        s = sample(0)
        s["knee"][0, 0] = 5
        _, _, _, h = step(s, memory)
        self.assertEqual(h[0], 0)
