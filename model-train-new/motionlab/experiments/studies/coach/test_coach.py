import unittest

import numpy as np

from motionlab.experiments.studies._shared.coach import Coach


class Reference:
    ids = np.arange(10)
    phase = np.arange(20) % 5

    def at(self, rows, age):
        return np.tile(age[:, None], (1, 10)), age <= 100


def state(q=0, depth=100, v=0, x=0):
    return {
        "q": np.full((1, 10), q),
        "depth": np.array([depth]),
        "v": np.array([[0, 0, v]]),
        "xy": np.array([[x, 0]]),
    }


def tick(c, a, b, fail=False):
    f = np.array([fail])
    return c.step(
        a,
        b,
        np.array([100.0]),
        np.array([1]),
        np.array([0]),
        Reference(),
        f,
        f,
        np.array([False]),
    )


class CoachTests(unittest.TestCase):
    def test_coordination(self):
        c = Coach("B", 1)
        a, b = state(), state(1)
        self.assertAlmostEqual(tick(c, a, b)["coordination"][0], 0.012)
        b["q"][:, 8:] = 0
        self.assertAlmostEqual(tick(c, a, b)["coordination"][0], 0.004)
        self.assertEqual(tick(c, a, b, True)["coordination"][0], 0)

    def test_brake_turn_lift_once(self):
        c = Coach("C", 1)
        a, b = state(v=-300), state(v=0)
        self.assertAlmostEqual(tick(c, a, b)["deceleration"][0], 0.6)
        self.assertEqual(tick(c, a, b)["deceleration"][0], 0)
        end = state(-1, 95, 50)
        terms = tick(c, b, end)
        self.assertAlmostEqual(terms["turn"][0], 0.35)
        self.assertAlmostEqual(terms["lift"][0], 0.06)
        tick(c, end, b)
        terms = tick(c, b, end)
        self.assertEqual(terms["turn"][0] + terms["lift"][0], 0)
        c.reset(0)
        self.assertEqual(tick(c, state(depth=115), state(-1, 100, 100))["lift"][0], 0)

    def test_anticipation_credits_early_fast_braking_only_when_enabled(self):
        a, b, end = (
            state(depth=30, v=-800),
            state(depth=36, v=-500),
            state(depth=40, v=-350),
        )
        baseline = tick(Coach("C", 1), a, b)
        self.assertEqual(baseline["deceleration"][0], 0)
        c = Coach("C", 1, anticipate=True)
        reward = tick(c, a, b)
        self.assertEqual(reward.keys(), baseline.keys())
        for name in reward.keys() - {"deceleration"}:
            np.testing.assert_array_equal(reward[name], baseline[name])
        risk = 0.5 * (0.2 / (70 / 800 + 0.2) + 800**2 / (800**2 + 2 * 70 * 1500))
        self.assertAlmostEqual(
            reward["deceleration"][0], 0.6 * risk * (800 / 1100 - 500 / 800)
        )
        self.assertGreater(tick(c, b, end)["deceleration"][0], 0)
        c.reset(0)
        near = tick(c, state(depth=90, v=-800), state(depth=96, v=-500))
        self.assertGreater(near["deceleration"][0], reward["deceleration"][0])

    def test_anticipation_budget_oscillation_and_exclusions(self):
        c = Coach("C", 1, anticipate=True)
        a, b = state(v=-800), state(v=-500)

        def brake(x, y, fail=False):
            return tick(c, x, y, fail)["deceleration"][0]

        self.assertEqual(brake(state(), state()), 0)
        first = brake(a, b)
        self.assertGreater(first, 0)
        self.assertEqual(brake(b, a), 0)
        self.assertEqual(brake(a, b), 0)
        total = first + brake(b, state())
        for speed in [800, 1000, 2000, 10000]:
            total += brake(state(), state(v=-speed)) + brake(state(v=-speed), state())
        self.assertLessEqual(total, 0.6)
        c.reset(0)
        self.assertAlmostEqual(brake(a, b), first)
        c.reset(0)
        self.assertEqual(brake(a, b, True), 0)
        c.reset(0)
        self.assertEqual(brake(a, state(depth=116)), 0)
        c.reset(0)
        tick(c, state(), state(-1, 95, 100))
        self.assertEqual(brake(a, b), 0)

    def test_credit_is_distinct_from_followup_and_reset(self):
        c = Coach("C", 1)
        first = state()
        lift = state(-1, 95, 50)
        higher = state(-2, 90, 50)

        def step(a, b, t, fail=False):
            done = np.array([fail])
            c.step(
                a,
                b,
                np.array([100]),
                np.array([t]),
                np.array([3]),
                Reference(),
                done,
                done,
                np.array([False]),
            )

        step(first, lift, 4)
        step(lift, higher, 23)
        self.assertEqual(c.audit["observed_200"].sum(), 0)
        step(higher, higher, 24)
        self.assertEqual(c.audit["continued_200"][3], 1)
        c.reset(0)
        step(first, lift, 4)
        step(lift, higher, 24, True)
        c.reset(0)
        step(first, first, 24)
        self.assertEqual(c.audit["turns"][3], 2)
        self.assertEqual(c.audit["early_end"][3], 1)
        self.assertEqual(c.audit["observed_200"][3], 1)

    def test_refunds_and_resets(self):
        c = Coach("D", 1)
        a, b = state(), state(x=10)
        self.assertEqual(tick(c, b, a)["correction"][0], 0)
        cost = tick(c, a, b)["correction"][0]
        self.assertLess(cost, 0)
        self.assertAlmostEqual(tick(c, b, a)["correction"][0], -0.8 * cost)
        tick(c, a, b)
        c.reset(0)
        self.assertEqual(tick(c, b, a)["correction"][0], 0)

    def test_curriculum(self):
        c = Coach("D", 20)
        self.assertIsNone(c.roles())
        for _ in range(10):
            c.count[:] = 5
            c.credit[:] = [5, 5, 4, 0, 1]
            roles = c.roles()
            if roles is not None:
                np.testing.assert_array_equal(np.bincount(roles), c.slots)
            self.assertTrue((c.slots >= [4, 2, 2, 2, 2]).all())
            self.assertLessEqual(c.slots.max(), 6)
            self.assertEqual(c.slots.sum(), 20)
        self.assertEqual(c.slots[3], 6)
