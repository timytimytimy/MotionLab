"""Episode credit, paired noise, KL rollback and sagittal channel tests."""

import argparse
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from motionlab.body.token_layout import BodyLayout
from motionlab.experiments.tracking import Session, arguments, settings
from motionlab.infra.policy_execution import HeadExecution
from motionlab.models.dense_expert import DenseActor
from motionlab.tasks.tracking_rules import (
    TrackingRules,
    onset_severity,
    progress_credit,
    safe_substeps,
)
from motionlab.training.dense_ppo import bounded_actor_step
from motionlab.training.online import gae
from motionlab.training.output_lattice import OutputLattice, law
from motionlab.training.sagittal import Sagittal
from motionlab.training.window_ppo import prepare
from tests.test_dense_expert import draw, library, make, options


def intact():
    data = torch.zeros(4, 3, 12, dtype=torch.double)
    data[:, :, 8:11] = torch.tensor([1.0, 1.5, 260.0])
    return data


class CreditTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_prefix_cuts_bootstrap_but_keeps_failure_and_valid_truncation(self):
        r = TrackingRules(prefix_stop=True, progress=True)
        readings = intact()
        readings[1, 0, 8] = -0.2
        sample = SimpleNamespace(points=torch.zeros(3, 8, 3))
        fit = SimpleNamespace(
            quality=torch.ones(3), motion=torch.tensor([1.0, 1.0, 0.0])
        )
        credit = torch.full((4, 3), 5)
        credit[1, 0] = 3
        values = r.outcome(
            torch.tensor([True, True, False]),
            readings,
            torch.zeros(3, dtype=torch.bool),
            sample,
            sample,
            None,
            None,
            fit,
            substeps=credit,
            weight=torch.full((3,), 700.0),
        )
        reward, duration, terminal, failure, _ = values
        self.assertEqual(duration.tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(terminal.tolist(), [True, False, False])
        self.assertTrue(torch.equal(terminal, failure))
        self.assertLess(reward[0], 0.0)
        self.assertGreater(reward[1], 0.0)
        self.assertEqual(reward[2], 0.0)
        a = gae(
            reward[None],
            torch.zeros_like(reward)[None],
            duration[None],
            terminal[None],
            torch.full_like(reward, 100),
            gamma=0.9,
        )
        torch.testing.assert_close(a[0, 0], reward[0])
        torch.testing.assert_close(a[0, 1], reward[1] + 90)
        # The worst post-failure window cannot change this action's ranking.
        readings[3, 0, 8] = -100.0
        later = progress_credit(readings, credit, fit, failure, torch.full((3,), 700.0))
        torch.testing.assert_close(later[0], reward[0])
        credit[1, 0] = 0
        earlier = progress_credit(
            readings, credit, fit, failure, torch.full((3,), 700.0)
        )
        self.assertLess(earlier[0], reward[0])

    def test_complete_time_credit_at_the_decision_boundary(self):
        def score(readings, steps, continuous):
            fit = SimpleNamespace(quality=torch.zeros(3), motion=torch.zeros(3))
            return progress_credit(
                readings,
                steps,
                fit,
                torch.zeros(3, dtype=torch.bool),
                torch.full((3,), 700.0),
                continuous=continuous,
            )

        metrics = intact()
        kept = torch.full((4, 3), 5)
        # Failure at the last substep of decision one and at the first
        # substep of decision two have the same violation severity.
        metrics[-1, 0, 8] = metrics[0, 1, 8] = -0.05
        kept[-1, 0], kept[0, 1] = 4, 0
        a, b = score(metrics, kept, False), score(metrics, kept, True)
        torch.testing.assert_close(a[:2], b[:2], atol=0, rtol=0)
        self.assertAlmostEqual(float(b[2] - a[2]), 0.75)
        self.assertAlmostEqual(float(b[2] + b[1] - b[0]), 0.75 / 20, places=6)
        for rew, expected in [(a, False), (b, True)]:
            r = torch.stack([rew[[0, 2]], rew[[2, 1]]])
            adv = gae(
                r,
                torch.zeros_like(r),
                torch.tensor([[1.0, 1.0], [0.0, 1.0]]),
                torch.tensor([[True, False], [False, True]]),
                torch.zeros_like(r[0]),
                gamma=0.90,
                lam=0.95,
            )
            self.assertEqual(bool(adv[0, 1] > adv[0, 0]), expected)
        with self.assertRaises(ValueError):
            options("--training-score", "continuous")

    def test_penalty_reads_first_2ms_event_only(self):
        world = SimpleNamespace(
            joint_trace=torch.zeros(3, 5, 2, dtype=torch.float64),
            m=SimpleNamespace(jnt_range=np.array([[-1.0, 1.0], [-1.0, 1.0]])),
            idx=[0, 1],
            loads=np.zeros((3, 5, 3)),
        )
        world.loads[:, :, :2] = 210.0
        world.joint_trace[0, 0, 0] = 1 + np.deg2rad(0.1)
        world.joint_trace[1, 4, 1] = -1 - np.deg2rad(0.1)
        world.joint_trace[2, 3, 0] = 1 + np.deg2rad(5)
        world.loads[2, 1, 0] = 0
        readings = intact()
        readings[0, :, 8] = torch.tensor([-0.1, -0.1, -5])
        ok = safe_substeps(world, readings[0])
        self.assertEqual(ok.tolist(), [0, 4, 1])
        severity = onset_severity(world, readings[0], ok)
        torch.testing.assert_close(
            severity, torch.tensor([1 / 11, 1 / 11, 1.0], dtype=torch.float64)
        )
        # An arbitrarily bad suffix within the same 10 ms sensor window
        # cannot worsen the first joint or first loss-of-contact sample.
        world.joint_trace[0, 1:, 1] = -3
        world.loads[0, 1, 0] = 0
        readings[0, 0, 8] = -np.rad2deg(2.0)
        readings[0, 0, 9:11] = 0
        torch.testing.assert_close(onset_severity(world, readings[0], ok), severity)
        with self.assertRaisesRegex(ValueError, "Onset"):
            options("--onset-severity")
        self.assertTrue(
            options(
                "--training-stop",
                "prefix",
                "--training-score",
                "progress",
                "--onset-severity",
            ).onset_severity
        )

    def test_20ms_and_22ms_breaches_use_identical_windows(self):
        metrics = intact()
        metrics[1, 0, 8] = -0.1
        metrics[2, 1, 8] = -3.0
        intact_steps = torch.full((4, 3), 5)
        intact_steps[1, 0] = 4
        intact_steps[2, 1] = 0
        severities = torch.zeros(4, 3, dtype=torch.float64)
        severities[1, 0] = severities[2, 1] = 1 / 11
        fixture = (
            metrics,
            intact_steps,
            SimpleNamespace(quality=torch.ones(3), motion=torch.zeros(3)),
            torch.tensor([True, True, False]),
            torch.full((3,), 700.0),
        )
        old = progress_credit(*fixture)
        new = progress_credit(*fixture, onset=severities)
        self.assertLess(old[1], old[0])
        self.assertAlmostEqual(float(new[1] - new[0]), 0.75 / 20, places=6)
        self.assertEqual(old[2], new[2])

    def test_substeps_count_first_contact_or_limit_and_partial_motion(self):
        world = SimpleNamespace(
            joint_trace=torch.zeros(3, 5, 2),
            m=SimpleNamespace(jnt_range=np.array([[-1.0, 1.0], [-1.0, 1.0]])),
            idx=[0, 1],
            loads=np.zeros((3, 5, 3)),
        )
        world.loads[:, :, :2] = 200
        world.joint_trace[0, 1, 0] = 1.01
        world.loads[1, 3, 0] = 0
        readings = intact()
        readings[0, 2, 3] = 32
        self.assertEqual(safe_substeps(world, readings[0]).tolist(), [1, 3, 4])
        fit = SimpleNamespace(
            quality=torch.ones(3), motion=torch.tensor([1.0, 0.0, -1.0])
        )
        reward = progress_credit(
            intact(),
            torch.full((4, 3), 5),
            fit,
            torch.zeros(3, dtype=torch.bool),
            torch.full((3,), 700.0),
        )
        self.assertGreater(reward[0], reward[1])
        self.assertGreater(reward[1], reward[2])

    def test_log_scales_match_total_and_split_and_never_reset_on_resume(self):
        a = options(
            "--expert-shared",
            "0.5",
            "--expert-rms",
            ".2",
            "--expert-gamma",
            ".9",
            "--expert-kl",
            ".03",
            "--training-stop",
            "prefix",
            "--training-score",
            "progress",
        )
        lib = library()
        s = Session(lib, a, "cpu")
        self.assertEqual(s.discount, {"gamma": 0.9, "lam": 0.95})
        ch, fraction = law(s.policy.actor)
        self.assertAlmostEqual(fraction, 0.5, places=6)
        self.assertAlmostEqual(float(ch.detach().square().sum() / 3), 0.04, places=6)
        prev = deepcopy(s.policy)
        e = HeadExecution(s.policy, "cpu", 3)
        b = draw(s.policy, e)
        stats = s.update_windows(
            s.ppo, [prepare(s.policy, b, **s.discount)], e, s.lattice, 10
        )
        self.assertLessEqual(stats["joint_kl"], 0.03 + 1e-8)
        self.assertEqual(stats["critic_epochs"], 10)
        self.assertEqual(stats["normalizer_count"], 12)
        self.assertFalse(torch.equal(prev.actor.log_std, s.policy.actor.log_std))
        resumed = Session(lib, a, "cpu", deepcopy(s.record({})))
        torch.testing.assert_close(
            resumed.policy.state_dict(), s.policy.state_dict(), atol=0, rtol=0
        )
        for flag, value in (
            ("--expert-shared", "1"),
            ("--expert-rms", "0"),
            ("--expert-kl", "nan"),
            ("--mirror-weight", "-1"),
        ):
            with self.assertRaises(ValueError):
                options(flag, value)
        parser = argparse.ArgumentParser()
        arguments(parser)
        with self.assertRaises(ValueError):
            settings(
                parser.parse_args(["in", "out", "--updates", "1", "--expert-kl", ".03"])
            )

    def test_changing_split_alone_preserves_noise_power(self):
        actor = make().actor
        start = law(actor)[0].square().sum()
        OutputLattice.initialize(actor, fraction=0.45)
        updated, fraction = law(actor)
        self.assertAlmostEqual(fraction, 0.45, places=6)
        torch.testing.assert_close(start, updated.square().sum())
        OutputLattice.initialize(actor, rms=0.2)
        self.assertAlmostEqual(law(actor)[1], 0.45, places=6)

    def test_fixed_directions_do_not_freeze_the_mean_or_scale_or_change_first_draw(
        self,
    ):
        lib = library()
        extra = ("--expert-shared", ".5", "--expert-rms", ".2", "--expert-kl", ".03")
        args = options(*extra, "--fixed-exploration-basis")
        with torch.random.fork_rng(devices=[]):
            normal = Session(lib, options(*extra), "cpu")
            base = draw(normal.policy, HeadExecution(normal.policy, "cpu", 4))
        live = Session(lib, args, "cpu")
        execution = HeadExecution(live.policy, "cpu", 4)
        batch = draw(live.policy, execution)
        torch.testing.assert_close(batch.raw, base.raw, atol=0, rtol=0)
        actor = live.policy.actor
        initial = actor.action_weight.detach().clone()
        self.assertNotIn("actor.exploration_basis", normal.policy.state_dict())
        self.assertEqual(
            list(dict(live.policy.named_parameters())),
            list(dict(normal.policy.named_parameters())),
        )
        self.assertFalse(actor.noise_weight.requires_grad)
        self.assertTrue(actor.action_weight.requires_grad)
        self.assertNotEqual(
            actor.noise_weight.data_ptr(), actor.action_weight.data_ptr()
        )
        before = law(actor)[0]
        grad = torch.autograd.grad(
            before.sum(), (actor.action_weight, actor.log_std), allow_unused=True
        )
        self.assertIsNone(grad[0])
        self.assertTrue(grad[1].abs().sum() > 0)
        stat = live.update_windows(
            live.ppo,
            [prepare(live.policy, batch, **live.discount)],
            execution,
            live.lattice,
            3,
        )
        self.assertTrue(
            stat["lattice_action_updated"] and stat["lattice_latent_updated"]
        )
        self.assertFalse(torch.equal(actor.action_weight, initial))
        self.assertFalse(torch.equal(law(actor)[0], before))
        torch.testing.assert_close(actor.noise_weight, initial, atol=0, rtol=0)
        marginal = law(actor)[0].square().sum(1).sqrt()
        torch.testing.assert_close(marginal.float(), live.policy.marginal_std())
        saved = deepcopy(live.record({}))
        resumed = Session(lib, args, "cpu", saved)
        torch.testing.assert_close(
            resumed.policy.actor.noise_weight, initial, atol=0, rtol=0
        )
        torch.testing.assert_close(
            law(resumed.policy.actor)[0], law(actor)[0], atol=0, rtol=0
        )
        with self.assertRaisesRegex(ValueError, "noise projection mismatch"):
            Session(lib, options(*extra), "cpu", saved)
        del saved["policy"]["state"]["actor.exploration_basis"]
        with self.assertRaisesRegex(ValueError, "noise projection mismatch"):
            Session(lib, args, "cpu", saved)

    def test_rejected_update_restores_adam_and_parameters(self):
        net = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for p in net.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        prior = deepcopy((net.state_dict(), opt.state_dict()))
        scale, _ = bounded_actor_step(net, opt, lambda: 1.0, 0.02)
        self.assertEqual(scale, 0)
        torch.testing.assert_close(
            (net.state_dict(), opt.state_dict()), prior, rtol=0, atol=0
        )

    def test_reflection_is_involutive_including_standardized_angles_and_previous_command(
        self,
    ):
        muscle = tuple(("side:" + s, str(i)) for s in "rl" for i in range(177))
        mid = tuple(
            ("side:mid", "spine", "axis:" + k)
            for k in ("flex_extension", "lat_bending", "axial_rotation")
        )
        joints = mid + tuple(("side:" + s, str(i)) for s in "rl" for i in range(14))
        actor = DenseActor(
            BodyLayout(muscle, joints, ((-1.0, 1.0),) * 31, tuple(range(429))),
            target_shape=(10, 12),
            widths=(32,),
            body_center=[1, 1, 1, 1, 11, 12],
            body_scale=[1, 1, 1, 1, 2, 3],
        )
        m = Sagittal(actor)
        x = torch.randn(4, 4061)
        y = m.reflect(x)
        torch.testing.assert_close(m.reflect(y), x)
        torch.testing.assert_close(y[:, 3:7], x[:, [6, 5, 4, 3]])
        torch.testing.assert_close(y[:, 75], x[:, 252])
        torch.testing.assert_close(y[:, 429], x[:, 606])
        torch.testing.assert_close(y[:, -122] * 2 + 11, x[:, -121] * 3 + 12)
        torch.testing.assert_close(
            y[:, -12:],
            x[:, [-8, -7, -6, -5, -12, -11, -10, -9, -3, -4, -1, -2]]
            * torch.tensor([1, -1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1]),
        )
        u = torch.rand(4, 354)
        self.assertEqual(m.loss(u, u[:, m.motor]).item(), 0)
        self.assertGreater(m.loss(u, u).item(), 0)
