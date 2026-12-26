import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from squat_stance import rays, targets
from squat_tracking import Tracker, episode_indices, excitation_proxy


class TrackingTest(unittest.TestCase):
    def test_absolute_yaw_and_width(self):
        heel = np.array([[0.0, -0.1, 0.02], [0.0, 0.1, 0.02]])
        axis = np.array([[0.2, 0.01, 0], [0.2, -0.01, 0]])
        anchor, r = targets(heel, heel + axis, np.tile(np.eye(3), (2, 1, 1)), 0.4, 30)
        np.testing.assert_allclose(anchor[:, 1], [-0.2, 0.2])
        direction = (r @ axis[:, :, None])[:, :, 0]
        np.testing.assert_allclose(
            np.degrees(np.arctan2(direction[:, 1], direction[:, 0])), [-30, 30]
        )

    def test_friction_cone(self):
        for mu in (0, 0.2, 1.0):
            z = rays(mu) @ np.random.default_rng(4).uniform(size=(4, 80))
            self.assertTrue(np.all(np.linalg.norm(z[:2], axis=0) <= mu * z[2] + 1e-12))

    def test_no_cross_episode_offset(self):
        np.testing.assert_array_equal(episode_indices([2, 3, 1]), [0, 0, 2, 2, 2, 5])
        with self.assertRaises(ValueError):
            episode_indices([2, 0])

    def test_inverse_activation(self):
        x = np.array([0.1, 0.7])
        u = np.array([0.7, 0.2])
        y = x.copy()
        for _ in range(20):
            k = 0.5 + 1.5 * y
            y += 0.0005 * (u - y) / np.where(u > y, 0.01 * k, 0.04 / k)
        params = np.tile([0.01, 0.04, 0.0], (2, 1))
        np.testing.assert_allclose(
            excitation_proxy(np.stack([x, y]), params)[0], u, atol=1e-5
        )

    def test_reset_offset_is_fixed(self):
        actor = SimpleNamespace(raw=lambda x, g, h, s: x + g)
        env = SimpleNamespace(bias=np.full(438, 0.45))
        x = torch.ones(1, 438)
        with patch("squat_tracking.read", return_value=(x, None, None)):
            policy = Tracker.relative(actor, env, None, x)
        torch.testing.assert_close(policy(x, x, None, None), torch.full_like(x, 0.45))
        torch.testing.assert_close(
            policy(x + 0.1, x, None, None), torch.full_like(x, 0.55)
        )
        self.assertTrue(torch.all(policy(x, 3 * x, None, None) == 1))

    def test_first_event_ppo(self):
        from squat_tracking_ppo import outcome

        self.assertEqual(
            outcome(
                {"valid_transition": False, "reason": "joint_range ankle_angle_l"},
                False,
            ),
            (True, False),
        )
        self.assertEqual(
            outcome({"valid_transition": False, "reason": "solver"}, False),
            (False, False),
        )
        self.assertEqual(outcome({"valid_transition": True}, True), (True, True))

    def test_joint_kl_shrinks_all_actor_channels_without_touching_value(self):
        from squat_tracking_ppo import accept_step, actor_copy, gaussian

        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action_net = torch.nn.Linear(2, 438)
                self.value_net = torch.nn.Linear(2, 1)
                self.log_std = torch.nn.Parameter(torch.zeros(438))

            def get_distribution(self, x):
                return SimpleNamespace(
                    distribution=torch.distributions.Normal(
                        self.action_net(x), self.log_std.exp()
                    )
                )

        p = Policy()
        x = torch.ones(5, 2)
        old = gaussian(p, x)
        init = actor_copy(p)
        with torch.no_grad():
            p.action_net.bias.add_(1.0)
            p.log_std.add_(0.1)
            p.value_net.bias.add_(2.0)
        v = p.value_net(x).detach().clone()
        report = accept_step(p, x, old, init, 0.02)
        self.assertGreater(report["proposed_kl"], 100)
        self.assertLessEqual(report["accepted_kl"], 0.02)
        self.assertGreater(report["fraction"], 0)
        torch.testing.assert_close(p.value_net(x), v)
        torch.testing.assert_close(
            p.log_std, torch.full_like(p.log_std, report["fraction"] * 0.1)
        )
