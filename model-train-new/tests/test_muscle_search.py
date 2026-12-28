"""Regression tests for continuous muscle exploration and guided search boundaries."""

import unittest
import numpy as np
import torch

from motionlab.models.short_history import Excitation, ShortHistoryActor
from motionlab.training.online import entropy
from motionlab.data.feedback import forecast_fit


class ExcitationMaps(unittest.TestCase):
    def test_symmetric_continuous_invertible_tails(self):
        for name in ("logit", "tangent"):
            f = Excitation(name)
            a = torch.tensor(
                [1e-5, 0.0002, 0.05, 0.35, 0.5, 0.85, 0.93, 0.999, 1 - 1e-5],
                dtype=torch.float64,
            )
            z = f.inverse(a).requires_grad_()
            torch.testing.assert_close(f(z), a, atol=1e-14, rtol=1e-10)
            torch.testing.assert_close(f(-z), 1 - a)
            grad = torch.autograd.grad(f(z).sum(), z)[0]
            self.assertTrue((grad > 0).all())
            torch.testing.assert_close(grad.log(), f.log_jacobian(z))
            ls = torch.full_like(z, -2.3, requires_grad=True)
            loss = entropy(z.detach(), z.detach(), ls.detach(), z, ls, f)
            for g in torch.autograd.grad(loss, [z, ls]):
                self.assertTrue(torch.isfinite(g).all())

    def test_stance_unchanged_but_boundary_noise_can_change_output(self):
        a = torch.linspace(0.0, 1.0, 354)
        motors = [ShortHistoryActor(mapping=name) for name in ("logit", "tangent")]
        for net in motors:
            net.initialize_stance(a)
            torch.testing.assert_close(
                net.excite(net.head.bias), a.clamp(1e-5, 1 - 1e-5), atol=2e-7, rtol=1e-6
            )
        low, high = (
            float(net.excite(net.head.bias.detach()[0] + 0.1)) for net in motors
        )
        self.assertTrue(low < 0.0001 and high > 0.005)

    def test_forecast_scale_is_not_fixed_to_saturation(self):
        codes = np.eye(3)
        desired = np.eye(3)
        for scale in (2.0, 11.0):
            predicted = forecast_fit(
                codes, desired, measured=desired * scale, logit_scale=scale
            )
            np.testing.assert_allclose(codes[:-1] @ predicted, desired[1:] * scale)


class GuidedPolicy(unittest.TestCase):
    @staticmethod
    def motor(forecast=True, channels=2):
        from motionlab.models import ResponsiveMotor

        gen = torch.Generator().manual_seed(300)

        def w(*size):
            return torch.randn(*size, dtype=torch.double, generator=gen) * 0.4

        d, h = channels + 2, 7
        return ResponsiveMotor(
            indices=torch.arange(d),
            center=torch.zeros(d, dtype=torch.double),
            scale=torch.ones(d, dtype=torch.double),
            encoder=w(d, h),
            bias=w(h),
            base=w(h, channels),
            axes=w(h, channels),
            response=w(h, 3),
            forecast=w(h, h) if forecast else None,
        )

    def test_actor_has_exact_deployment_memory_and_resets_only_completed_lanes(self):
        from motionlab.training.guided_ppo import MuscleActor

        for recurrent in (True, False):
            net = self.motor(recurrent)
            actor = MuscleActor(net)
            memory = None
            forward = [net.controller(), net.controller()]
            gen = torch.Generator().manual_seed(102)
            for i in range(6):
                states = torch.randn(2, 5, generator=gen, dtype=torch.double)
                states[:, -1] = 0.0
                if i in (0, 3):
                    states[0, -1] = 1.0
                    forward[0] = net.controller()
                actual, memory = actor(states, None, memory)
                expected = torch.stack(
                    [f(s[:-1]) for f, s in zip(forward, states, strict=True)]
                )
                torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)

    def test_paired_execution_errors_are_causal_and_blockwise(self):
        from motionlab.experiments.guided import execution_error
        from motionlab.tasks.squat_progress import PERIOD, BLOCK

        pulse = execution_error(12, 0.001, 354, False)
        continuous = execution_error(12, 0.001, 354, True)
        self.assertEqual(continuous.shape, (PERIOD, 354))
        np.testing.assert_array_equal(pulse[:BLOCK], continuous[:BLOCK])
        self.assertFalse(pulse[BLOCK:].any())
        self.assertTrue(continuous[-1].any())
        np.testing.assert_array_equal(
            continuous, np.repeat(continuous[::BLOCK], BLOCK, axis=0)[:PERIOD]
        )
        with self.assertRaises(ValueError):
            execution_error(0, 0.001, 354, True)

    def test_budget_failure_reset_and_rollout_replay(self):
        from pathlib import Path
        from motionlab.body.anatomy import stand_state
        from motionlab.body.subjects import build, standing
        from motionlab.infra.native import NativeWorld
        from motionlab.models.short_history import Value
        from motionlab.training.guided_ppo import MuscleActor, sample
        from motionlab.training.ppo import replay

        web = Path(__file__).resolve().parents[1] / "runs" / "web-source"
        if not web.exists():
            self.skipTest("Requires local Web geometry")
        m = build()
        x = stand_state(m, standing(m, web, 350))
        world = NativeWorld(m, 3, 1)
        self.addCleanup(world.close)
        actor = MuscleActor(self.motor(channels=m.nu))
        batch, (obs, target), log = sample(
            actor, Value(), world, x, None, 101, 0.001, ticks=157
        )
        self.assertEqual(log["steps"], 785)
        self.assertGreater(log["completed"], 0)
        self.assertTrue(batch.state[1:, :, -1].any())
        self.assertEqual(len(obs), log["decisions"])
        self.assertTrue(torch.isfinite(target).all())
        self.assertEqual(replay(actor, batch, grad=False)[1].item(), 0.0)
