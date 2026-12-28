import unittest

import torch
from torch.distributions import MultivariateNormal, kl_divergence

from motionlab.experiments.studies._shared.network import Agent, N, P, forecast_loss
from motionlab.experiments.studies._shared.optim import advantages, labels


class Learning(unittest.TestCase):
    def test_no_cross_reset_or_early_labels(self):
        # Transition 10 ends in a failure. The terminal frame can be a label,
        # but a reset is never a successor of any earlier observation.
        x = torch.arange(42).float()[:, None, None].expand(-1, 2, P)
        done = torch.zeros(42, 2, dtype=torch.bool)
        done[10, 0] = True
        y, mask = labels(x, x + 1, torch.zeros(42, 2, 2), done)
        self.assertTrue(mask[2 * 3, 0])
        self.assertFalse(mask[2 * 4, 0])
        self.assertTrue(mask[2 * 4 + 1, 0])
        self.assertFalse(mask[0, 2])
        torch.testing.assert_close(y[1, :, 0], torch.tensor([8.0, 16.0, 32.0]))
        self.assertFalse(mask[-1].any())
        pred = torch.zeros_like(y, requires_grad=True)
        forecast_loss(pred, y, mask).backward()
        self.assertTrue((pred.grad[~mask] == 0).all())

    def test_advantage_stops(self):
        reward = torch.tensor([[1.0], [2.0], [13.0]])
        done = torch.tensor([[False], [True], [False]])
        got = advantages(
            reward, torch.zeros_like(reward), done, torch.ones(1), gamma=1, lam=1
        )
        torch.testing.assert_close(got, torch.tensor([[3.0], [2.0], [14.0]]))

    def test_gaussian_matches_full_covariance(self):
        torch.manual_seed(7)
        q = torch.linalg.qr(torch.randn(N, 31, dtype=torch.float64)).Q
        net = Agent(q).double()
        old = net.sigmas().detach() * torch.tensor([1.003, 0.99])
        mu = torch.rand(2, N, dtype=torch.float64)
        prev = mu + torch.randn_like(mu) * 0.00004

        def gaussian(mean, s):
            cov = torch.eye(N, dtype=q.dtype) * s[0].square() + (q @ q.T) * (
                s[1].square() - s[0].square()
            )
            return MultivariateNormal(mean, covariance_matrix=cov)

        b = gaussian(prev, old)
        new = gaussian(mu, net.sigmas())
        cmd = b.sample()
        ratio, kl, h = net.stats(cmd, prev, old, mu)
        torch.testing.assert_close(ratio.log(), new.log_prob(cmd) - b.log_prob(cmd))
        torch.testing.assert_close(kl, kl_divergence(b, new))
        torch.testing.assert_close(h, new.entropy().mean() / N)

    def test_raw_sample_and_action_gradient(self):
        torch.manual_seed(12)
        net = Agent(torch.eye(N, 31))
        mean, v, z = net(torch.randn(8, 804))
        self.assertEqual(mean.shape, (8, 354))
        self.assertEqual(z.shape, (8, 128))
        self.assertEqual(v.shape, (8,))
        raw = net.sample(mean.detach(), torch.Generator().manual_seed(2))
        r, k, _ = net.stats(raw, mean.detach(), net.sigmas().detach(), mean)
        torch.testing.assert_close(r, torch.ones_like(r))
        torch.testing.assert_close(k, torch.zeros_like(k))
        (r * torch.arange(8)).mean().backward()
        for layer in (
            net.action,
            net.coordination,
            net.intent,
            net.body[0],
            net.muscle[0],
        ):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
