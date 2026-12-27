import unittest
from types import SimpleNamespace

import numpy as np
import torch
from joint_course import (
    COMMANDS,
    TARGET,
    TASKS,
    Fresh,
    boundary_scale,
    dominant_fraction,
    responses,
    score,
)
from muscle_exploration import axis_scale
from torch import nn


class JointCourse(unittest.TestCase):
    def test_bilateral_only_when_supported(self):
        for i, c in enumerate(COMMANDS[:3]):
            gain = np.zeros((3, 2))
            gain[i, 0] = TARGET[i]
            self.assertLessEqual(score(gain, c, True, 0, False, 0), 0)
            gain[i, 1] = TARGET[i]
            self.assertEqual(score(gain, c, True, 0, False, 0), 1)
            self.assertLess(score(gain, c, False, 0, False, 0), 0)
            self.assertLess(score(gain, c, True, 0, True, 0), 0)
            self.assertLess(score(gain, c, True, 40, False, 0), 1)
            gain[(i + 1) % 3] = 7
            self.assertEqual(score(gain, c, True, 0, False, 0), 1)
            self.assertLess(score(gain, COMMANDS[-1], True, 0, False, 0), 0)

    def test_same_squat_cannot_pass_three_commands(self):
        reports = [
            {"task": t, "bilateral": TARGET, "hit": True, "fall": False, "support": 1}
            for t in TASKS
        ]
        self.assertFalse(any(responses(reports)["passed"]))
        for r, c in zip(reports, COMMANDS, strict=True):
            r["bilateral"] = c * TARGET
        self.assertTrue(all(responses(reports)["passed"]))
        reports[-1]["support"] = 0.5
        self.assertFalse(any(responses(reports)["passed"]))
        with self.assertRaises(ValueError):
            responses(reports[:-1])

    def test_lead_bonus_only_rewards_larger_relative_gain(self):
        c = COMMANDS[0]
        movement = np.repeat(TARGET[:, None], 2, axis=1)

        def bonus(m):
            return score(m, c, True, 0, False, 0, True) - score(m, c, True, 0, False, 0)

        self.assertEqual(bonus(movement), 0)
        movement[1:] *= 0.2
        self.assertAlmostEqual(bonus(movement), 0.4)
        self.assertEqual(score(movement, c, False, 0, False, 0, True), -1)

    def test_dominant_motion(self):
        reports = [
            {"support": 1, "fall": False, "bilateral": i * TARGET} for i in range(5)
        ]
        self.assertAlmostEqual(dominant_fraction(reports), 1)
        for r in reports:
            r["bilateral"] = TARGET
        self.assertIsNone(dominant_fraction(reports))

    def test_exploration_covariance(self):
        s = axis_scale(5, 2)
        a = torch.tensor([0.0, 0.01, 0.4, 0.9, 1.0], dtype=torch.double)
        q = torch.linalg.qr(torch.randn(5, 5, dtype=torch.double)).Q
        g = boundary_scale(a, q, s)
        self.assertTrue((g > 0).all())
        self.assertLess(g[0], g[2])
        torch.testing.assert_close(
            (g[:, None] * q * s).square().sum(), s.square().sum()
        )

    def test_task_neutral_init_and_roundtrip(self):
        pi = nn.Module()
        pi.enc = nn.Sequential(nn.Linear(277, 32))
        pi.dec = nn.Sequential(nn.Linear(2173, 354))
        pi.obs_norm = pi.goal_norm = nn.Identity()
        pi.requires_grad_(False)
        teacher = SimpleNamespace(
            pi=pi,
            order=torch.arange(438),
            hand=nn.Linear(204, 62),
            shoulder=nn.Linear(64, 22),
        )
        t = SimpleNamespace(model=teacher, env=SimpleNamespace(bias=np.full(438, 0.1)))
        x = torch.zeros(1, 2692, dtype=torch.double)
        obs = torch.cat([x.expand(4, -1), torch.tensor(COMMANDS)], 1)
        for mode in ("direct", "latent"):
            p = Fresh(t, x, mode, 0.008)
            dist, value = p(obs)
            torch.testing.assert_close(p.decode(dist.mean), p.base.expand(4, -1))
            torch.testing.assert_close(
                p.axes.T @ p.axes, torch.eye(438, dtype=torch.double)
            )
            self.assertEqual(value.shape, (4,))
            self.assertTrue(all(v.requires_grad for v in p.teacher.parameters()))
            p(torch.ones_like(obs))[0].mean.sum().backward()
            self.assertTrue(all(v.grad is not None for v in p.teacher.parameters()))
