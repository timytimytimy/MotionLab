"""Boundary and negative controls for causal flexion and score accounting."""

import unittest
from pathlib import Path

import numpy as np

PUBLIC = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v148"


class IntentTests(unittest.TestCase):
    def test_sampling_independent(self):
        from dip_intent import advance

        whole = advance(0.1, -0.2, 0.9, 8)
        half = advance(0.1, -0.2, 0.9, 8, 0.005)
        np.testing.assert_allclose(whole, advance(*half, 0.9, 8, 0.005), rtol=1e-14)
        x, v = 0.0, 0.0
        for _ in range(500):
            x, v = advance(x, v, 1.0, 9.0)
            self.assertTrue(0 <= x <= 1.0 and v >= -1e-12)
        self.assertAlmostEqual(x, 1.0)
        for u in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                advance(0.0, 0.0, u, 9.0)

    def test_no_clock(self):
        from types import SimpleNamespace

        from dip_intent import IntentEnv

        e = SimpleNamespace(ctrl=SimpleNamespace(memory=lambda: np.arange(7)))
        x = np.arange(1154)
        o = IntentEnv.observe(e, x)
        x[-1] = -1
        np.testing.assert_array_equal(o, IntentEnv.observe(e, x))
        self.assertEqual(o.shape, (1160,))
        self.assertEqual(o[-10], x[-4])
        np.testing.assert_array_equal(o[-7:], np.arange(7))

    def test_config_guard(self):
        from types import SimpleNamespace

        from dip_intent import IntentEnv

        e = SimpleNamespace(signature=["intent-v1"])
        with self.assertRaisesRegex(ValueError, "intent checkpoint"):
            IntentEnv.reset(
                e,
                options={
                    "checkpoint": {"config": e.signature, "hash": "bad", "state": {}}
                },
            )

    def test_density_does_not_multiply_events(self):
        from dip_intent import integrated_reward

        for n in (50, 100, 150):
            total = sum(
                integrated_reward(0.8 + b, b, n) for b in [2] + [0] * (n - 2) + [8]
            )
            self.assertAlmostEqual(total, 10.8)
        for bad in [(-1, 5, 150), (np.nan, 0, 150), (1, 0, 0)]:
            with self.assertRaises(ValueError):
                integrated_reward(*bad)

    def test_early_reverse_and_energy(self):
        from balance_review import load
        from intent_review import scores

        d = load(PUBLIC, "intent-0.5")
        scores(d)
        i = next(i for i, x in enumerate(d["trace"]) if x[20])
        d["filters"][i][0] = 0
        with self.assertRaisesRegex(ValueError, "causal switch"):
            scores(d)
        d["peak_positive_side_J"] = 1e-7
        with self.assertRaisesRegex(ValueError, "contact energy"):
            scores(d)

    def test_real_reward_counterexample(self):
        from balance_review import load
        from dip_intent import integrated_reward
        from intent_review import scores

        d = load(PUBLIC, "intent-0.5")
        hold = load(PUBLIC, "hold-0.5-0.5")
        a, b = scores(d), scores(hold)
        self.assertLess(a[0], b[0])
        self.assertGreater(a[1], b[1])
        self.assertGreater(a[3], b[3])
        last = 0
        total = 0
        for row, c in zip(d["trace"], d["filters"], strict=True):
            task = 2 * (row[20] - last) + 8 * (row[0] == d["stop_ms"])
            total += integrated_reward(c[3], task, d["horizon"])
            last = row[20]
        self.assertAlmostEqual(total, a[1])

    def test_progress_changed(self):
        from balance_review import load
        from intent_review import progress_check

        d = load(PUBLIC, "intent-0.5")
        record = load(PUBLIC, "scores")["intent-0.5"]
        progress_check(d, record)
        record["cost"][0] -= 0.001
        with self.assertRaisesRegex(ValueError, "progress rewards"):
            progress_check(d, record)
