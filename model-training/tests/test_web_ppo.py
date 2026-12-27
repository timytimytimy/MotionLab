import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from high_knee import model_id
from web_ppo import EndToEnd, Residual, objective, restore_policy, returns, stability
from whole_body_ab import update


class TestWebPPO(unittest.TestCase):
    def test_finite_episode(self):
        def score(d, end, supported=True):
            x = np.array(d, float)
            return returns(
                objective(
                    x,
                    np.zeros_like(x),
                    np.full(len(x), supported),
                    200 - x,
                    np.zeros_like(x),
                    400,
                    end,
                )
            )

        self.assertEqual(float(score([0] * 300, "timeout")[0]), -2.0)
        self.assertLess(score([400, 0], "fall", False)[0], -5.0)
        success = score([0, 400, 0], "recovered")
        self.assertGreater(success[0], 8.0)
        self.assertEqual(success[0], score([0, 400, 400, 0], "recovered")[0])
        self.assertEqual(success[0] - score([0, 400, 0], "timeout")[0], 10.0)

    def test_identity_and_update(self):
        torch.manual_seed(7)
        w = torch.rand(438, 6, dtype=torch.double)
        p = Residual(w)
        x = torch.eye(6, dtype=w.dtype)
        with torch.no_grad():
            old, v = p(x)
            torch.testing.assert_close(old.mean, w.T, rtol=0, atol=0)
            a = old.sample()
            logp = old.log_prob(a).sum(1)
        adv = torch.arange(len(x)).double()
        stats = update(
            p,
            torch.optim.Adam(p.parameters(), lr=1e-5),
            [(x, a, logp, old.mean, old.scale, adv, adv + v)],
        )
        self.assertEqual(stats["log_error"], 0.0)
        self.assertLessEqual(stats["kl"], 0.02)
        self.assertGreater(stats["kl"], 0.0)
        torch.testing.assert_close(w, p.base)

    def test_hold_is_not_farmable(self):
        np.testing.assert_allclose(
            stability([1, 2, 0, 1, 2, 3], [0] * 6), [0.04, 0.04, 0, 0, 0, 0.04]
        )
        self.assertLess(stability([0], [30])[0], 0)

    def test_checkpoint_fractions(self):
        w = torch.ones(438, 3, dtype=torch.double)
        p = Residual(w)
        with torch.no_grad():
            p.head.weight.fill_(0.1)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "saved.pt"
            torch.save(
                {"policy": p.state_dict(), "knee_model": model_id(), "epoch": 2}, path
            )
            self.assertEqual(restore_policy(p, path, 0.5), 2)
            self.assertAlmostEqual(float(p.head.weight.detach().mean()), 0.05)
            restore_policy(p, path, 0.0)
            self.assertEqual(p.head.weight.count_nonzero(), 0)
            with self.assertRaises(ValueError):
                restore_policy(Residual(w + 1), path)

    def test_direct_clone_preserves_centers_and_trains_actor(self):
        class Small(torch.nn.Module):
            def __init__(self, state):
                super().__init__()
                self.pi = SimpleNamespace(obs_norm=lambda x: x)
                self.mapping = torch.nn.Linear(6, 438)

            def forward(self, x):
                return self.mapping(x[:, -6:])

        torch.manual_seed(7)
        obs = torch.randn(4, 2692, dtype=torch.double)
        weights = torch.rand(438, 4, dtype=torch.double)
        with patch("web_ppo.Trunk", Small):
            p = EndToEnd(
                {
                    "head.weight": weights,
                    "centers": torch.zeros(4, 2580, dtype=torch.double),
                },
                0.001,
            )
        with torch.no_grad():
            p.centers.copy_(
                torch.cat([obs[:, :2141], p.teacher(obs).tanh(), obs[:, -1:]], 1)
            )
            torch.testing.assert_close(p(obs)[0].mean, weights.T, atol=0, rtol=0)
        p(obs + 0.1)[0].mean.sum().backward()
        self.assertGreater(float(p.teacher.mapping.weight.grad.norm()), 0.0)
        self.assertGreater(float(p.head.weight.grad.norm()), 0.0)
        self.assertTrue(all(t.requires_grad for t in p.parameters()))
        x = obs + 0.1
        with torch.no_grad():
            dist, values = p(x)
            raw = dist.sample()
            logs = dist.log_prob(raw).sum(1)
        y = torch.arange(len(obs), dtype=torch.double)
        stats = update(
            p,
            torch.optim.Adam(p.parameters(), lr=1e-5),
            [(x, raw, logs, dist.mean, dist.scale, y, y + values)],
            separate=True,
        )
        self.assertLessEqual(stats["kl"], 0.02)
        self.assertGreater(stats["trunk_kl"], 0)
        self.assertGreater(stats["readout_kl"], 0)
        self.assertGreater(p.value_net.weight.detach().norm().item(), 0)
