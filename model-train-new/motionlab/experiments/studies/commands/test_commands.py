"""Invariants of the command-conditioned actor and the two distinct action distributions."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import model
from motionlab.data.optimization import solve_soft_qp
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.command import strict
from motionlab.experiments.studies._shared.conditional import (
    GoalActor,
    code,
    command_data,
    load_actor,
)
from motionlab.experiments.studies._shared.feedback import Feedback
from motionlab.experiments.studies._shared.feedback import test as serial
from motionlab.experiments.studies._shared.skill_model import (
    DepthLayer,
    SkillPolicy,
    explore,
    summary,
)
from motionlab.experiments.studies.commands.command_eval import millimeters
from motionlab.experiments.studies.commands.command_ppo import command_update

ROOT = PROJECT_ROOT / "runs"


class PolicyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.obs = torch.randn(6, 533)
        q = torch.linalg.qr(torch.randn(354, 31))[0]
        self.actor = GoalActor(Feedback(q, "abs"))
        self.net = SkillPolicy(
            self.actor,
            torch.randn(177),
            torch.randn(177, 4) * 0.01,
            torch.randn(354, 8) * 0.01,
            gated=True,
        )
        with torch.no_grad():
            self.net.slope.normal_()
            self.net.curvature.fill_(0.4)

    def test_fractional_command_is_not_truncated(self):
        self.assertIsInstance(millimeters("180.0"), int)
        self.assertEqual(millimeters("182.5"), 182.5)
        for value in (0, -0.1, np.inf, "nan"):
            with self.assertRaises(ValueError):
                millimeters(value)

    @torch.no_grad()
    def test_piecewise_linear_feedback_turns_off_at_both_adjacent_knots(self):
        head = DepthLayer(
            torch.zeros(177),
            torch.eye(177, 2),
            torch.eye(354, 2),
            140,
            160,
            release=180,
        )
        self.net.extra.append(head)
        c = torch.tensor([0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
        self.assertEqual(head.local(c).tolist(), [0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0])
        with self.assertRaises(ValueError):
            DepthLayer(head.origin, head.embed, head.sy, 140, 160, release=155)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "knots.pt"
            head.w.normal_()
            torch.save(self.net.checkpoint(), p)
            other = SkillPolicy.load(p)
            self.assertEqual(other.extra[-1].release, 180)
            self.assertTrue(
                torch.equal(self.net.act(self.obs, c[:6]), other.act(self.obs, c[:6]))
            )

    def test_exact_start_and_roundtrip(self):
        y = self.actor.body(self.obs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "goal.pt"
            torch.save(self.actor.checkpoint(), path)
            fresh = load_actor(path)
            self.assertTrue(all(p.requires_grad for p in fresh.body.parameters()))
            self.assertTrue(torch.equal(fresh.act(self.obs, 0.0), y))
            self.assertTrue(torch.equal(fresh.act(self.obs, 1.0), y))
        self.assertTrue(torch.equal(self.net.act(self.obs, 0.0), y))

    def test_single_and_batch_with_same_distribution(self):
        c = torch.tensor([0.0, 1.0, 0.25, 0.5, 1.0, 0.75])
        x = torch.column_stack((self.obs, c))
        with torch.no_grad():
            self.actor.command.weight.normal_(0, 0.0001)
        for agent in (self.actor, self.net):
            mu, v, _ = agent(x)
            self.assertEqual(mu.shape, (6, 354))
            self.assertEqual(v.shape, (6,))
            for i in range(6):
                torch.testing.assert_close(
                    mu[i], agent.act(self.obs[i], float(c[i])), atol=1e-6, rtol=2e-5
                )
            acts = agent.sample(mu, torch.Generator().manual_seed(23))
            ratio, kl, _ = agent.stats(acts, mu, agent.sigmas().detach(), mu)
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
            torch.testing.assert_close(kl, torch.zeros_like(kl))
        mu.mean().backward()
        for p in self.actor.body.parameters():
            self.assertIsNotNone(p.grad)

    def test_high_level_one_ratio_per_trial(self):
        c = torch.tensor([0.5, 1.0])
        eps = torch.tensor([[1.0, -1.0, 0.4, -0.4], [0.6, -0.6, 0.7, -0.7]])
        ret = eps * torch.tensor([[1.0], [-1.0]])
        old = self.net.command_gain(c).detach()
        stats = command_update(self.net, c, eps, ret, 0.05)
        diff = self.net.command_gain(c) - old
        self.assertEqual(stats["actions"], 8)
        self.assertLessEqual(stats["kl"], 0.42**2 / 2 + 1e-6)
        self.assertGreater(diff[0], 0)
        self.assertLess(diff[1], 0)

    def test_extension_has_no_jump_or_regression(self):
        low = self.net.act(self.obs, 1.0)
        layer = DepthLayer(
            torch.zeros(177), torch.randn(177, 3), torch.randn(354, 7), 160, 200
        )
        layer.w.data.normal_(0, 0.1)
        self.net.extra.append(layer)
        self.assertTrue(torch.equal(self.net.act(self.obs, 1.0), low))
        torch.testing.assert_close(
            self.net.act(self.obs, 1.0000001), low, atol=1e-6, rtol=1e-5
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "skill.pt"
            torch.save(self.net.checkpoint(), path)
            net = SkillPolicy.load(path)
            c = torch.tensor([0.0, 1.0, 0.3, 1.25, 1.5, 2.0])
            mu = net(torch.column_stack((self.obs, c)))[0]
            self.assertEqual(mu.shape, (6, 354))
            self.assertTrue(torch.equal(mu, self.net.act(self.obs, c)))

    @torch.no_grad()
    def test_responsive_directions_equal_explicit_feature_sum_after_save(self):
        layer = DepthLayer(
            torch.zeros(177), torch.randn(177, 3), torch.randn(4, 354, 5), 200, 220
        )
        layer.w.normal_(0, 0.1)
        self.net.extra.append(layer)
        feat = layer.features(self.obs)
        w = torch.randn(6, 4, 5)
        expected = torch.einsum("bf,bfk,fmk->bm", feat, w, layer.sy)
        torch.testing.assert_close(layer.direction(self.obs, w), expected)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "feature.pt"
            torch.save(self.net.checkpoint(), path)
            loaded = SkillPolicy.load(path)
            cmd = code(220)
            torch.testing.assert_close(
                loaded.act(self.obs, cmd), self.net.act(self.obs, cmd)
            )
            torch.testing.assert_close(
                loaded.act(self.obs[:1], cmd)[0], loaded.act(self.obs[0], cmd)
            )

    @torch.no_grad()
    def test_frontier_keeps_quadratic_gain_without_relabelling_commands(self):
        layer = DepthLayer(
            torch.zeros(177), torch.randn(177, 3), torch.randn(354, 3), 200, 220
        )
        layer.w.normal_(0, 0.1)
        layer.gain.fill_(0.87)
        layer.curvature.fill_(0.23)
        self.net.extra.append(layer)
        restricted = self.net.frontier(213)
        self.assertEqual(self.net.extra[-1].high, 220)
        self.assertEqual(restricted.extra[-1].high, 213)
        for g in (120, 160, 200, 201, 205, 212, 213):
            torch.testing.assert_close(
                self.net.act(self.obs, code(g)), restricted.act(self.obs, code(g))
            )
        with self.assertRaises(ValueError):
            self.net.frontier(222)

    @torch.no_grad()
    def test_recovery_band_and_new_depth_share_the_same_trunk(self):
        def add(net, low, high, release=None):
            layer = DepthLayer(
                torch.zeros(177),
                torch.randn(177, 3),
                torch.randn(354, 4),
                low,
                high,
                release=release,
            )
            layer.w.normal_(0, 0.01)
            net.extra.append(layer)

        add(self.net, 160, 200)
        deeper = copy.deepcopy(self.net)
        add(self.net, 180, 200, 220)
        narrower = self.net.respace(200, 10)
        self.assertEqual(self.net.extra[-1].low, 180)
        add(deeper, 200, 210)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.net.extend_from(deeper)
        combined = narrower.extend_from(deeper)
        for g in (120, 140, 160, 181, 190, 197, 200):
            self.assertTrue(
                torch.equal(
                    narrower.act(self.obs, code(g)), combined.act(self.obs, code(g))
                )
            )
        for g in (210, 220):
            self.assertTrue(
                torch.equal(
                    deeper.act(self.obs, code(g)), combined.act(self.obs, code(g))
                )
            )
        deeper.slope.add_(0.01)
        with self.assertRaisesRegex(ValueError, "different learned"):
            narrower.extend_from(deeper)

    def test_safety_and_accuracy_are_joint_requirements(self):
        row = {"passed": True, "depth_mm": 165.0, "independent_excess_deg": 0.0}
        self.assertTrue(strict(row, 160))
        for update in [
            {"depth_mm": 165.01},
            {"independent_excess_deg": 0.001},
            {"passed": False},
        ]:
            self.assertFalse(strict(row | update, 160))

    def test_soft_constrained_step(self):
        sol = solve_soft_qp(
            np.eye(2),
            np.array([-2.0, -1.0]),
            np.array([0.0]),
            np.array([[1.0, 0.0]]),
            4.0,
        )
        np.testing.assert_allclose(sol, [1.0, 1.0], atol=1e-6)

    @unittest.skipUnless(
        (ROOT / "depth-rl/refined/policy.pt").is_file(), "private weights not installed"
    )
    def test_real_step_replay_and_command_matrix(self):
        m = model()
        with np.load(ROOT / "verified/web.npz") as w:
            x = stand_state(m, w)
            data = command_data(m, w, [120, 140, 160])
            self.assertEqual(data["reset"].shape, (3, 5 + len(x)))
            np.testing.assert_array_equal(data["reset"][:, 5:], np.tile(x, (3, 1)))
        net = SkillPolicy.load(ROOT / "depth-rl/refined/policy.pt")
        g = np.array([120, 140, 160])
        with torch.no_grad():
            weights = net.gains(torch.tensor(code(g), dtype=torch.float32))
        run = explore(m, x, net, g, weights, 3)
        s = summary(run, g)
        self.assertTrue(s["hit"].all())
        for i, goal in enumerate(g):
            r = serial(m, x, lambda obs, goal=goal: net.act(obs, code(goal)), 1)
            with np.load(ROOT / f"depth-rl/refined/{goal}.npz") as old:
                for key in ("u", "states", "metrics", "loads"):
                    np.testing.assert_array_equal(r[key], old[key][: len(r[key])])
            self.assertAlmostEqual(s["depth"][i], r["metrics"][:, 2].max(), delta=0.02)


if __name__ == "__main__":
    unittest.main()
