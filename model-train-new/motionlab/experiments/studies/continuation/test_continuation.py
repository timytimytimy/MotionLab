"""Isolated checks for continuation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.data.optimization import solve_soft_qp
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.command import LastLayer
from motionlab.experiments.studies._shared.conditional import GoalActor, code
from motionlab.experiments.studies._shared.continuation import (
    Candidate,
    basis_probes,
    build,
    local_features,
    smooth_features,
    training_path,
)
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import Feedback
from motionlab.experiments.studies._shared.skill_model import (
    DepthLayer,
    SkillPolicy,
    summary,
)
from motionlab.experiments.studies.continuation.continuation import (
    budget_limits,
    closure,
)
from motionlab.experiments.studies.continuation.robust_skill import (
    FeedbackTrials,
    commands,
)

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
