"""Full-depth audits, physical branch budgets and closed-loop network regressions."""

import unittest

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import model
from motionlab.data.feedback import (
    MotorNet,
    ResponsiveMotor,
    constrained_fit,
    estimate_transition,
    excitation_basis,
    local_policy,
    simulate,
)
from motionlab.data.search import bounded_step
from motionlab.evaluation import motor_noise
from motionlab.evaluation.replay import check, count_steps
from motionlab.evaluation.validation import evaluate
from motionlab.experiments.settings import ROOT as PROJECT_ROOT

RUNS = PROJECT_ROOT / "runs"
WEB = RUNS / "verified/web.npz"
WEIGHT = RUNS / "deep/encoder/encoded/policy.pt"


class LearningTest(unittest.TestCase):
    def test_symmetric_probes_do_not_move_unavailable_channels(self):
        matrix = np.array([[1.0, 0], [0.0, 1], [1.0, 2], [2.0, 1], [0.0, 1.0]])
        u = np.array([0.0, 1.0, 0.003, 0.95, 0.99999])
        Z = excitation_basis(matrix, u, 0.001)
        np.testing.assert_allclose(Z.T @ Z, np.eye(2), atol=1e-12)
        np.testing.assert_array_equal(Z[[0, 1, 4]], 0.0)
        for sign in [-1, 1]:
            probes = u + sign * 0.001 * Z.T
            np.testing.assert_array_equal(probes, probes.clip(0, 1))
        with self.assertRaises(ValueError):
            excitation_basis(matrix, np.zeros(5), 0.001)

    def test_local_fit_limits_leverage_of_a_remote_branch(self):
        X = np.array([[[0.01], [-0.01], [0.02], [-0.02], [3.0]]])
        Y = X.copy()
        Y[0, -1, 0] = -3.0
        self.assertLess(estimate_transition(X, Y, 1e-8, False).item(), 0)
        self.assertGreater(estimate_transition(X, Y, 1e-8, True).item(), 0.99)

    def test_equal_control_budget_includes_unused_tail(self):
        cfg = {"duration": 400, "hold": 61, "iterations": 2, "windows": 3, "block": 4}
        self.assertEqual(count_steps(cfg, 461), 281645)
        self.assertEqual(count_steps(cfg, 120), 72840)
        self.assertEqual(count_steps(cfg, 4), 4 + 2 * (1 + 31 * 3 + 7) * 12)
        with self.assertRaises(ValueError):
            count_steps(cfg, 462)

    def test_actually_delivered_direction_near_saturation(self):
        seq = np.array([[0.999, 0.25]])
        basis = np.eye(2)
        trials = np.clip(
            seq[None] + 0.1 * np.vstack([np.zeros(2), basis])[:, None], 0, 1
        )
        errors = (trials[:, 0] - np.array([1.3, -0.15])).T
        step = bounded_step(seq, basis, trials, 0.1, errors, np.zeros((1, 3)), 0.02)
        self.assertTrue(np.all((seq + step >= -1e-12) & (seq + step <= 1 + 1e-12)))
        self.assertAlmostEqual(step[0, 1], -0.25, places=6)
        self.assertGreaterEqual(step[0, 0], 0.0)

    def test_value_recursion_reduces_measured_deviation(self):
        x = np.tile(np.array([[1.0], [-1.0]]), (4, 1, 1))
        samples = {"X": x, "Y": x * 1.1, "B": np.ones((4, 1, 1))}
        gain = local_policy(samples, action_cost=0.01)
        self.assertTrue(np.all(np.abs(1.1 + gain) < 1.0))

    def test_correction_fit_preserves_nominal_controls(self):
        H = np.array([[1.0, 0, 0], [1.0, 1, 0]])
        base = np.array([[0.2], [0.3]])
        dz = np.array([[0, 0, 0.1]])
        W = constrained_fit(H, base, dz, np.array([[-0.1]]), 1e-7)
        np.testing.assert_allclose(H @ W, base)
        self.assertAlmostEqual((dz @ W).item(), -0.1, places=5)

    def test_actor_is_differentiable_without_a_time_input(self):
        f = np.random.default_rng(15)
        net = ResponsiveMotor(
            np.arange(5),
            np.zeros(5),
            np.ones(5),
            f.normal(size=(7, 4)),
            np.ones(4),
            np.full((4, 3), 0.08),
            f.normal(size=(4, 3)) * 0.1,
            f.normal(size=(4, 3)) * 0.1,
            f.normal(size=(5, 7)),
            np.ones(7),
        ).float()
        x = torch.tensor(f.normal(size=(3, 5)))
        result = net(x)
        torch.testing.assert_close(result[1], net(x[1]))
        self.assertEqual(tuple(result.shape), (3, 3))
        self.assertTrue((result >= 0).all() and (result <= 1).all())
        result.sum().backward()
        for parameter in net.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_noise_budget_is_reproducible(self):
        a = motor_noise(4, 354, 1e-5, 17)
        np.testing.assert_array_equal(a, motor_noise(4, 354, 1e-5, 17))
        self.assertIsNone(motor_noise(2, 3, 0, 5))
        with self.assertRaises(ValueError):
            motor_noise(2, 3, -1, 0)


@unittest.skipUnless(
    WEB.exists() and WEIGHT.exists(), "requires local private movement policy"
)
class PhysicalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()
        with np.load(WEB, allow_pickle=False) as data:
            cls.x = stand_state(cls.m, data)
        net, cfg = MotorNet.load(WEIGHT)
        cls.r = simulate(cls.m, cls.x, net.float(), cfg["block"], cfg["period"])

    def test_reload_and_single_precision(self):
        r = self.r
        np.testing.assert_array_equal(r["states"][0], self.x)
        verdict = check(self.m, r, 400)
        self.assertEqual(verdict["pass"], 1)
        self.assertEqual(verdict["uninterrupted_ticks"], 461)
        for side in "RL":
            self.assertLess(verdict[f"hip_minus_knee_{side}_mm"], 0)
        self.assertEqual(check(self.m, r, 398)["pass"], 0)

    def test_prefix_cannot_earn_a_complete_rep(self):
        prefix = evaluate(
            {"initial": self.x, "period": self.r["period"]},
            lambda d, x, t: self.r["u"][t],
            1,
            self.m,
            max_steps=460,
        )
        self.assertFalse(check(self.m, prefix, 400)["pass"])
        self.assertEqual(prefix["period"], 461)
        with self.assertRaises(ValueError):
            evaluate({"initial": self.x, "period": 461}, None, 1, self.m, max_steps=462)

    def test_substep_loss_or_excursion_invalidates_later_peak(self):
        for key in ["loads", "excess_deg"]:
            copy = {**self.r, key: self.r[key].copy()}
            if key == "loads":
                copy[key][60, 2, 1] = 0.0
            else:
                copy[key][60] = 1e-9
            report = check(self.m, copy, 400)
            self.assertFalse(report["pass"])
            self.assertFalse(report["reached"])
            self.assertEqual(report["uninterrupted_ticks"], 60)
