"""Numerical tests for conditional rather than independent-action PPO ratios."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from motionlab.experiments.studies._shared.exploration import (
    RHO,
    Exploration,
    matched_scale,
    policy_stats,
)
from motionlab.experiments.studies._shared.network import Agent, N


class ExplorationTests(unittest.TestCase):
    def test_matched_sum_variance(self):
        i = np.arange(5)
        covariance = RHO ** np.abs(i[:, None] - i)
        self.assertAlmostEqual(matched_scale() ** 2 * covariance.sum(), 5)

    def test_conditional_likelihood_matches_full_covariance(self):
        torch.manual_seed(8)
        f = torch.linalg.qr(torch.randn(4, N, 31, dtype=torch.float64)).Q
        net = Agent(f[0]).double()
        mu = torch.rand(4, N, dtype=torch.float64, requires_grad=True)
        old = mu.detach() + torch.randn_like(mu) * 0.00003
        std = net.sigmas().detach() * torch.tensor([1.002, 0.998])
        rho = torch.tensor([[0.0], [0.0], [RHO], [0.0]], dtype=mu.dtype)
        cmd = old + torch.randn_like(mu) * 0.003
        data = {"width": 2, "rho": rho, "frames": f, "mu": old, "raw": cmd}
        ratio, kl, entropy = policy_stats(net, data, std, mu)

        def direct(mean, scale):
            center = mean.clone()
            # Only lane 0 survived into the second timestep.
            center[2] = mean[2] + RHO * (cmd[0] - mean[0])
            cov = torch.eye(N, dtype=mu.dtype) * scale[0] ** 2 + (
                f @ f.transpose(1, 2)
            ) * (scale[1] ** 2 - scale[0] ** 2)
            return MultivariateNormal(
                center, covariance_matrix=cov * (1 - rho**2)[:, :, None]
            )

        before = direct(old, std)
        after = direct(mu, net.sigmas())
        torch.testing.assert_close(
            ratio.log(), after.log_prob(cmd) - before.log_prob(cmd)
        )
        torch.testing.assert_close(kl, kl_divergence(before, after))
        torch.testing.assert_close(entropy, after.entropy().mean() / N)
        ratio[2].backward()
        self.assertTrue(mu.grad[0].abs().sum() > 0)
        self.assertEqual(mu.grad[1].abs().sum(), 0)
        self.assertEqual(mu.grad[3].abs().sum(), 0)

    def test_reset_clears_memory_and_marginal_variance_stays_constant(self):
        net = Agent(torch.eye(N, 31))
        env = SimpleNamespace(age=np.array([1, 0]))
        sampler = Exploration("persist", 4)
        gen = torch.Generator().manual_seed(10)
        mean = torch.zeros(2, N)
        prev, rho, _ = sampler.sample(net, env, mean, gen, None)
        self.assertEqual(float(rho.sum()), 0)
        state = gen.get_state()
        cmd, rho, _ = sampler.sample(net, env, mean, gen, prev)
        gen.set_state(state)
        fresh = net.sample(mean, gen)
        torch.testing.assert_close(cmd[1], fresh[1])
        torch.testing.assert_close(
            cmd[0], prev[0] * RHO + fresh[0] * np.sqrt(1 - RHO**2)
        )
        self.assertEqual(rho[1].item(), 0)

    def test_static_and_batched_frame_sampling_agree(self):
        torch.manual_seed(19)
        q = torch.linalg.qr(torch.randn(N, 31)).Q
        net = Agent(q)
        mu = torch.rand(8, N)
        stationary = net.sample(mu, torch.Generator().manual_seed(3))
        dynamic = net.sample(mu, torch.Generator().manual_seed(3), q.expand(8, -1, -1))
        torch.testing.assert_close(stationary, dynamic)
