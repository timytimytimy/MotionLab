"""Invariants of the command-conditioned actor and the two distinct action distributions."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from command_eval import millimeters, strict
from command_ppo import LastLayer, command_update
from conditional import GoalActor, code, command_data, load_actor
from continuation import (
    Candidate,
    basis_probes,
    budget_limits,
    build,
    closure,
    local_features,
    smooth_features,
    training_path,
)
from demonstrations import stand_state
from environment import PERIOD
from imitate import Feedback
from imitate import test as serial
from physics import model
from robust_skill import FeedbackTrials, commands
from skill_policy import DepthLayer, SkillPolicy, explore, summary
from skill_search import solve_soft_qp

ROOT = Path(__file__).resolve().parents[1] / "runs"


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

    @torch.no_grad()
    def test_localized_features_use_state_alone_across_reload(self):
        t = np.linspace(0.0, 2 * np.pi, PERIOD)
        states = np.c_[np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)]
        embed, shift = local_features(states, np.arange(2), np.ones(2), 2, 6)
        layer = DepthLayer(
            torch.from_numpy(states[0]).float(),
            torch.from_numpy(embed).float(),
            torch.randn(354, 2) * 0.01,
            160,
            200,
            localized=True,
        )
        layer.shift.copy_(torch.from_numpy(shift))
        layer.w.normal_()
        self.net.extra.append(layer)
        c = torch.tensor([0.0, 0.5, 1.0, 1.5, 1.75, 2.0])
        y = self.net.act(self.obs, c)
        # Different SIMD lanes may round a float32 result one ULP apart.
        torch.testing.assert_close(
            self.net.act(self.obs.flip(0), c.flip(0)), y.flip(0), atol=1e-7, rtol=1e-6
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "local.pt"
            torch.save(self.net.checkpoint(), path)
            fresh = SkillPolicy.load(path)
            self.assertTrue(torch.equal(fresh.act(self.obs, c), y))
            self.assertTrue(torch.equal(layer.shift, fresh.extra[-1].shift))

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
    def test_training_and_deployed_layers_issue_same_commands(self):
        for start, goal, rebase in (
            (160, 160, False),
            (160, 200, True),
            (200, 240, False),
        ):
            layer = DepthLayer(
                torch.zeros(177),
                torch.randn(177, 3) * 0.1,
                torch.randn(354, 6) * 0.01,
                min(start, goal - 20),
                goal,
                rebase,
            )
            candidate = Candidate(self.net, layer, start)
            trial = torch.randn_like(layer.w) * 0.1
            obs = self.obs
            pred = candidate.decode(
                obs,
                torch.full((len(obs), 1), code(goal)),
                trial.expand(len(obs), -1, -1),
            )
            trained = candidate.apply(trial)
            self.assertTrue(torch.equal(pred, trained.act(obs, code(goal))))
            for g in (120, 140, layer.low):
                self.assertTrue(
                    torch.equal(
                        self.net.act(obs, code(g)).clip(0, 1),
                        trained.act(obs, code(g)).clip(0, 1),
                    )
                )
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "feedback.pt"
                torch.save(trained.checkpoint(), path)
                self.net = SkillPolicy.load(path)
            self.assertTrue(torch.equal(pred, self.net.act(obs, code(goal))))
        with self.assertRaisesRegex(ValueError, "last trained"):
            build(None, None, self.net, 200, 260)

    def test_new_goal_inside_the_previous_taper_uses_deployed_prior_gain(self):
        old = DepthLayer(
            torch.zeros(177),
            torch.randn(177, 3),
            torch.randn(354, 2),
            180,
            200,
            release=220,
        )
        old.w.data.normal_(0, 0.01)
        self.net.extra.append(old)
        layer = DepthLayer(
            torch.zeros(177), torch.randn(177, 3), torch.randn(354, 3), 200, 210
        )
        candidate = Candidate(self.net, layer, 200)
        w = torch.randn_like(layer.w) * 0.05
        layer.release = 220
        for g in (201, 205, 210, 215, 220):
            direct = candidate.for_goal(self.obs, g, w.expand(len(self.obs), -1, -1))
            converted = candidate.apply(w).act(self.obs, code(g))
            self.assertTrue(torch.equal(direct, converted))
        trial = candidate.decode(self.obs, None, w.expand(len(self.obs), -1, -1))
        self.assertFalse(
            torch.equal(
                self.net.act(self.obs, code(200)), self.net.act(self.obs, code(210))
            )
        )
        self.assertTrue(torch.equal(trial, candidate.apply(w).act(self.obs, code(210))))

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

    def test_return_metric_cannot_reward_imitation_of_descent(self):
        ref = {"states": np.zeros((PERIOD + 1, 531)), "loads": np.zeros((PERIOD, 5, 3))}
        runs = {k: np.stack([r, r], axis=1) for k, r in ref.items()}
        runs["states"][: PERIOD - 50, 0] = 100.0
        runs["loads"][: PERIOD - 50, 0] = 100.0
        runs["states"][-1, 1, 1] = 0.02
        self.net.actor.body.scale.fill_(1)
        cl = closure(None, runs, ref, self.net)
        self.assertFalse(cl[:, 0].any())
        self.assertAlmostEqual(np.linalg.norm(cl[:, 1]), 0.02)

    @torch.no_grad()
    def test_current_observations_only_and_last_layer_exploration(self):
        t = np.linspace(0, 2 * np.pi, PERIOD)
        motion = np.c_[np.sin(t), 1 - np.cos(t), np.sin(2 * t), np.cos(t)]
        projection = smooth_features(motion, np.arange(3), np.ones(3), 3, 2)
        self.assertEqual(projection.shape, (4, 2))
        layer = DepthLayer(
            torch.zeros(4),
            torch.from_numpy(projection).float(),
            torch.randn(354, 3) * 0.02,
            160,
            200,
        )
        layer.w.normal_(0, 0.05)
        layer.curvature.fill_(0.3)
        layer.gain.fill_(1.25)
        self.net.extra.append(layer)
        cmd = torch.tensor([0.0, 0.5, 1.0, 1.25, 1.55, 2.0])
        gains = layer.command_gain(layer.local(cmd))
        actor = LastLayer(self.net)
        pred = actor.decode(self.obs, cmd[:, None], gains)
        self.assertTrue(torch.equal(pred, self.net.act(self.obs, cmd)))
        alt = actor.decode(self.obs, cmd[:, None], gains + 0.1)
        self.assertTrue(torch.equal(pred[:3], alt[:3]))
        self.assertFalse(torch.equal(pred[3:], alt[3:]))
        variants = layer.w.unsqueeze(0).repeat(len(cmd), 1, 1)
        shared = FeedbackTrials(self.net)
        self.assertTrue(
            torch.equal(pred, shared.decode(self.obs, cmd[:, None], variants))
        )
        variants[-1] += 1
        trial = shared.decode(self.obs, cmd[:, None], variants)
        self.assertTrue(torch.equal(pred[:-1], trial[:-1]))
        self.assertFalse(torch.equal(pred[-1], trial[-1]))
        samples = commands(layer, np.random.default_rng(7), False)
        self.assertGreater(samples[0], layer.low)
        self.assertTrue((np.diff(samples) > 0).all())
        self.assertEqual(samples[-1], layer.high)

    def test_safety_and_accuracy_are_joint_requirements(self):
        row = {"passed": True, "depth_mm": 165.0, "independent_excess_deg": 0.0}
        self.assertTrue(strict(row, 160))
        for update in [
            {"depth_mm": 165.01},
            {"independent_excess_deg": 0.001},
            {"passed": False},
        ]:
            self.assertFalse(strict(row | update, 160))

    def test_earliest_substep_failure_censors_peak(self):
        r = {
            "metrics": np.zeros((PERIOD, 2, 4)),
            "loads": np.zeros((PERIOD, 2, 5, 3)),
            "joints": np.zeros((PERIOD, 2, 6)),
        }
        r["metrics"][5, :, 2] = 90
        r["metrics"][30, :, 2] = 162
        r["joints"][30, :, 1::3] = 34
        r["loads"][:, :, :, :2] = 300
        r["loads"][14, 1, 2, 0] = 0
        s = summary(r, np.array([160, 160]))
        self.assertEqual(s["valid"].tolist(), [261, 14])
        self.assertEqual(s["depth"].tolist(), [162, 90])
        self.assertEqual(s["hit"].tolist(), [True, False])
        r["metrics"][14, 0, 0] = 30.1
        z, contact = training_path(r)
        self.assertEqual(z.tolist(), [[162, 90]])
        self.assertEqual(contact.tolist(), [False, True])
        s = summary(r, np.array([160, 160]))
        self.assertEqual(s["depth"].tolist(), [90, 90])
        self.assertFalse(s["hit"].any())

    def test_probes_keep_one_hidden_unit_active(self):
        for separate in (True, False):
            probes = basis_probes(np.random.default_rng(7), (3, 4), separate)
            np.testing.assert_allclose(probes @ probes.T, np.eye(12), atol=1e-12)
            nnz = abs(probes.reshape(12, 3, 4)).max(axis=-1) > 0
            self.assertTrue((nnz.sum(1) == (1 if separate else 3)).all())

    def test_soft_constrained_step(self):
        sol = solve_soft_qp(
            np.eye(2),
            np.array([-2.0, -1.0]),
            np.array([0.0]),
            np.array([[1.0, 0.0]]),
            4.0,
        )
        np.testing.assert_allclose(sol, [1.0, 1.0], atol=1e-6)

    def test_proposal_wall_sees_excursions_between_coarse_samples(self):
        r = {"metrics": np.zeros((PERIOD, 2, 4)), "joints": np.zeros((PERIOD, 2, 6))}
        r["metrics"][86, 0, 0] = -30.8
        r["joints"][-2, 1, 1] = 6
        constraints = budget_limits(r, np.full((31, 2), -1.0))
        np.testing.assert_allclose(constraints.max(axis=0), [0.8, 1.0])
        sol = solve_soft_qp(
            np.eye(2),
            np.array([-2.0, -1.0]),
            np.array([0.0]),
            np.array([[1.0, 0.0]]),
            4.0,
            walls=(np.array([-0.15]), np.array([[1.0, 0.0]])),
        )
        np.testing.assert_allclose(sol, [0.15, 1.0], atol=1e-6)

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
