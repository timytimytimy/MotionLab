"""PPO invariants independent of the private biomechanical assets."""

import unittest

import numpy as np
import torch
from kit_ablation import SIGMA, initialize, ratio_and_kl, returns, reward


class Ablation(unittest.TestCase):
    def test_density_before_clip(self):
        torch.manual_seed(19)
        old = torch.zeros(9, 354, dtype=torch.float64)
        eps = torch.randn_like(old)
        mu = old + torch.randn_like(old) * 0.0001
        sample = old + SIGMA * eps
        ratio, kl = ratio_and_kl(mu, old, eps)
        a = torch.distributions.Normal(old, SIGMA)
        b = torch.distributions.Normal(mu, SIGMA)
        torch.testing.assert_close(
            ratio, (b.log_prob(sample) - a.log_prob(sample)).sum(-1).exp()
        )
        torch.testing.assert_close(kl, torch.distributions.kl_divergence(a, b).sum(-1))
        identity, zero = ratio_and_kl(old, old, eps)
        torch.testing.assert_close(identity, torch.ones_like(identity))
        self.assertEqual(zero.sum(), 0)

    def test_dont_bootstrap_across_reset(self):
        rewards = torch.tensor([[1.0], [2.0], [10.0]])
        done = torch.tensor([[False], [True], [False]])
        v = torch.tensor([[1.0], [1.0], [2.0]])
        adv, target = returns(
            rewards, done, v, torch.tensor([10.0]), gamma=1.0, lam=1.0
        )
        torch.testing.assert_close(target, torch.tensor([[3.0], [2.0], [20.0]]))
        torch.testing.assert_close(adv, target - v)

    def test_feedback_zero_init(self):
        pi = torch.nn.Module()
        pi.dec = torch.nn.Sequential(torch.nn.Linear(9, 354))
        initialize(pi, "B", None)
        correction = torch.sigmoid(pi.dec(torch.randn(7, 9))) - 0.5
        self.assertEqual(correction.abs().max(), 0)

    def test_recovery_and_target(self):
        states = np.array(
            [[0, 0, 160, 0], [0, 0, 200, 0], [0, 0, 0, 0], [0, 0, 200, 60]]
        )
        bottom = reward(states, 0.35)
        standing = reward(states, 0.90)
        self.assertGreater(bottom[1], bottom[0])
        self.assertGreater(bottom[1], bottom[3])
        self.assertGreater(standing[2], standing[0])

    def test_reject_invalid_transition_and_sever_previous_return(self):
        from types import SimpleNamespace

        from kit_ablation import collect

        class Fake:
            def __init__(self):
                self.count = 0
                self.group = "C"
                self.ds = [None]
                self.t = SimpleNamespace(
                    obs=lambda batch, last: torch.ones(1, 1), goals=torch.ones(1, 1)
                )

            def features(self):
                return torch.zeros(1, 1), torch.zeros(1, 1)

            def offset(self):
                return 0.0

            def step(self, cmd, replace):
                self.count += 1
                if self.count == 2:
                    replace(0)
                return torch.tensor([1.0]), torch.tensor([False])

        class Stub:
            obs_norm = goal_norm = torch.nn.Identity()

            def __call__(self, x, g):
                return (0.2 * x + 0.2 * g).repeat(1, 354)

        data, _ = collect(
            Fake(), Stub(), lambda x: x[:, :1] * 0, 2, torch.Generator().manual_seed(3)
        )
        x, g, mu, _, _, target = data
        torch.testing.assert_close(x.flatten(), torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(g, x)
        torch.testing.assert_close(mu[:, 0], torch.tensor([0.0, 0.4]))
        torch.testing.assert_close(target, torch.ones(2))
