import unittest
from types import SimpleNamespace

import numpy as np

from motionlab.experiments.studies._shared.braking_credit import BrakingCredit


class Body:
    names = [
        f"{m}_{s}" for s in "rl" for m in ("recfem", "vasint", "vaslat", "vasmed")
    ] + ["psoas_r", "psoas_l"]
    actuator_actadr = np.arange(10)[::-1]

    def actuator(self, name):
        return SimpleNamespace(id=self.names.index(name))


def state(depth=30, down=200, act=0.1, knees=(10, 10), support=(1, 1), n=1):
    q = np.repeat(np.broadcast_to(act, (2,)), 4)
    return {
        "depth": np.full(n, depth),
        "v": np.tile([0.0, 0.0, -down], (n, 1)),
        "act": np.tile(np.r_[q, 0.0, 0.0][::-1], (n, 1)),
        "knee": np.tile(knees, (n, 1)),
        "support": np.tile(support, (n, 1)),
    }


def tick(c, a, b, *, fail=False, peak=None):
    terms = {"descent": np.array([1.0])}
    c.settle(
        terms,
        a,
        b,
        np.full(len(a["depth"]), 60.0),
        b["depth"] if peak is None else np.asarray(peak),
        np.asarray(fail),
    )
    assert set(terms) == {"descent", "expert"} and terms["descent"][0] == 1.0
    return terms["expert"]


class BrakingCreditTests(unittest.TestCase):
    def test_causal_relative_extra_credit(self):
        c = BrakingCredit(Body(), 1)
        a, b = state(), state(33, 100, 0.2)
        expected = 0.3 * (3 / 60) * (1 - 100 / 200) * (1 - 0.1 / 0.2)
        self.assertAlmostEqual(tick(c, a, b)[0], expected)
        # A sustained increase is measured against earlier states, not a
        # prescribed activation target or a compulsory increase every frame.
        end = state(34, 0, 0.2, knees=(5, 15))
        self.assertAlmostEqual(
            tick(c, b, end)[0], 0.3 * (4 / 60 - 3 / 60 * 0.5) * 0.25 * 0.5
        )

    def test_no_credit_for_tension_alone_or_unsupported_motion(self):
        for b in (
            state(30, 100, 0.2),
            state(33, 210, 0.2),
            state(33, -20, 0.2),
            state(33, 100, 0.1),
            state(33, 100, (0.2, 0.1)),
            state(33, 100, 0.2, support=(1, 0)),
            state(33, 100, 0.2, knees=(0, 10)),
            state(76, 100, 0.2),
        ):
            self.assertEqual(tick(BrakingCredit(Body(), 1), state(), b)[0], 0)
        c = BrakingCredit(Body(), 1)
        b = state(33, 100)
        b["act"][:, :2] = 1.0
        self.assertEqual(tick(c, state(), b)[0], 0)
        c.reset(0)
        self.assertEqual(tick(c, state(), state(33, 100, 0.3), fail=True)[0], 0)
        c.reset(0)
        self.assertEqual(tick(c, state(down=0), state(30, 0, 0.3))[0], 0)

    def test_independent_reset_overshoot_and_repeat(self):
        c = BrakingCredit(Body(), 2)
        a, b = state(n=2), state(33, 100, 0.2, n=2)
        original = tick(c, a, b, peak=[76, 33])
        self.assertEqual(original[0], 0)
        self.assertGreater(original[1], 0)
        np.testing.assert_array_equal(tick(c, b, state(36, 50, 0.3, n=2))[0], 0)
        c.reset(0)
        np.testing.assert_allclose(tick(c, a, b), original[::-1])

    def test_cumulative_cap(self):
        c = BrakingCredit(Body(), 1)
        total = 0.0
        for i in range(1, 61):
            a, b = state(i - 1, 200, 0.05), state(i, 0, 0.2)
            total += tick(c, a, b)[0]
            self.assertEqual(tick(c, a, b)[0], 0)
        self.assertGreater(total, 0)
        self.assertLessEqual(total, 0.3)
