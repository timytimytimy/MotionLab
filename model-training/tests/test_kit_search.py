"""Depth transfer, matching and strict selection without any private simulation assets."""

import unittest

import numpy as np
from kit_depth import CONTACT_DIM, Policy, act, convert, passes
from kit_search import accept, calibrate, delta, evaluate_trace, proposal, shift


class DepthSearch(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.old = {
            "Q": rng.normal(0, 0.03, (354, 3)),
            "center": np.zeros(180),
            "prior": np.full(354, 0.5),
            "period": np.array(100),
            "initial": np.zeros(531),
            "offset": rng.normal(0, 0.01, (9, 354)),
            "weight": rng.normal(0, 0.01, (5, 3, 180)),
            "bias": rng.normal(0, 0.01, (9, 3)),
        }
        self.net = convert(self.old)
        self.trace = {
            "states": rng.normal(0, 0.1, (101, 531)),
            "obs": rng.normal(0, 0.1, (100, CONTACT_DIM + 708)),
        }
        self.direction = {
            k: rng.normal(0, 0.001, self.net[k].shape)
            for k in ("weight", "offset", "sense")
        }

    def test_policy_equivalence_and_exact_direction(self):
        p = Policy(self.net, 180)
        y = p.batch(self.trace)
        for i, x in enumerate(self.trace["states"][:-1]):
            np.testing.assert_allclose(
                y[i].clip(0, 1), act(self.old, x, i / 100), atol=1e-13
            )
        update = shift(self.net, self.direction, 1)
        d = delta(p, self.trace, self.direction)
        for goal, frac in ((160, 0.1), (170, 0.55), (180, 1)):
            np.testing.assert_allclose(
                Policy(update, goal).batch(self.trace) - y, frac * d, atol=1e-13
            )
        self.assertGreater(np.linalg.norm(d), 0)
        self.assertFalse(np.any(self.net["weight_slope"]))

    def test_calibration_includes_saturation(self):
        raw = np.array([1.1, 1, 0.5, 0, -0.1])
        perturb = np.ones_like(raw)
        s = calibrate(raw, perturb, 0.005)
        actual = np.array([(raw + a * s).clip(0, 1) - raw.clip(0, 1) for a in (-1, 1)])
        self.assertAlmostEqual(np.sqrt(np.mean(actual**2)), 0.005)

    def test_invalid_pair_and_ties_do_not_update_policy(self):
        rows = [{"rank": [v], "recovered": v == 3} for v in [0, 3, 2, 2]]
        p, weights, cap = proposal(self.net, self.trace, [self.direction] * 2, rows)
        self.assertIs(p, self.net)
        self.assertEqual(weights, [0, 0])
        self.assertEqual(cap, 0)

    def test_recovery_is_separate_from_achieving_depth(self):
        m = np.zeros((100, 7))
        m[:41, 2] = 166 * np.sin(np.arange(41) * np.pi / 40)
        j = np.zeros((100, 6))
        j[:, 1::3] = m[:, 2:3] / 3
        loads = np.zeros((100, 5, 3))
        loads[:, :, :2] = 310
        trace = {
            "metrics": m,
            "joints": j,
            "loads": loads,
            "period": 100,
            "u": np.full((100, 354), 0.3),
            "coupled_mm": np.zeros(100),
            "coupled_deg": np.zeros(100),
            "excess_deg": np.zeros(100),
        }
        row = evaluate_trace(trace, 180)
        self.assertTrue(row["recovered"])
        self.assertFalse(row["passed"])
        self.assertFalse(passes([row], 3, 180))
        self.assertFalse(accept(evaluate_trace(trace, 160), row, 162))
        loads[5, 2, 1] = 0
        broken = evaluate_trace(trace, 180)
        self.assertEqual(broken["prefix"], 5)
        self.assertFalse(broken["recovered"])
        self.assertLess(broken["valid_mm"], row["depth_mm"])
        self.assertFalse(accept({"passed": True, "depth_mm": 162}, broken, 162))
