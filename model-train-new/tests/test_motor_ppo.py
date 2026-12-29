import unittest
from copy import deepcopy

import torch
from torch import nn
from motionlab.training.motor_noise import MotorNoise, principal_modes
from motionlab.training.motor_ppo import MotorPPO, MotorReplay
from motionlab.training.ppo import trainable
from tests.test_family import synthetic


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        net = synthetic()
        net.response_context = nn.Parameter(torch.randn(8, 2) * 0.04)
        net.response_map = nn.Parameter(
            torch.randn(10, net.body.axes.shape[1] + net.body.response.shape[1]) * 0.002
        )
        nn.init.normal_(net.body.encoder, std=0.008)
        nn.init.normal_(net.body.response, std=0.002)
        self.net = net.double()

    def encode(self, x):
        return self.net.encode(x)


class MotorTests(unittest.TestCase):
    def test_conditional_likelihood_and_chunk_boundaries(self):
        torch.manual_seed(426)
        a = torch.randn(3, 11, 8, dtype=torch.double)
        q = principal_modes(a, 3)
        z = torch.randn(9, 4, 8, dtype=torch.double)
        for m in [
            MotorNoise(q[:, :0]),
            MotorNoise(q[:, :0], rho=0.8),
            MotorNoise(q, share=0.6),
            MotorNoise(q, share=0.6, rho=0.8),
        ]:
            x = m.draw(z)
            torch.testing.assert_close(m.whiten(x), z)
            torch.testing.assert_close(m.whiten(x[4:], x[3:4]), z[4:])
            # Direct comparison to the dense finite trajectory Gaussian.
            size = 9 * 8
            chol = (
                m.draw(
                    torch.eye(size, dtype=z.dtype).reshape(size, 9, 8).transpose(0, 1)
                )
                .transpose(0, 1)
                .reshape(size, size)
                .T
            )
            d = torch.randn_like(x) * 0.02
            shift = m.whiten(d)
            delta = (shift * z - 0.5 * shift.square()).sum((0, 2))
            p = torch.distributions.MultivariateNormal(
                torch.zeros(size, dtype=z.dtype), chol @ chol.T
            )
            flatten = lambda v: v.transpose(0, 1).reshape(4, -1)
            torch.testing.assert_close(
                delta, p.log_prob(flatten(x - d)) - p.log_prob(flatten(x))
            )
            self.assertAlmostEqual(float((chol @ chol.T).trace()), size)

    def test_replay_trunk_and_resume(self):
        torch.manual_seed(73)
        c = torch.randn(2, 4, dtype=torch.double).repeat(2, 1)
        states = torch.randn(7, 4, 358, dtype=torch.double)
        actor = Small()
        eps = torch.randn(7, 4, 354, dtype=torch.double)
        law = MotorNoise(principal_modes(eps.transpose(0, 1), 3), share=0.6, rho=0.7)
        duration = torch.ones(7, 4)
        duration[4:, 0] = 0
        term = torch.zeros_like(duration, dtype=torch.bool)
        term[3, 0] = True
        term[-1, 1:] = True
        reward = torch.randn_like(duration)
        for scope in ("head", "full"):
            net = deepcopy(actor)

            def step(learner):
                a = learner.replay.actor
                with torch.no_grad():
                    series = []
                    prev = None
                    for x in states:
                        row = a.net(x, a.encode(c), prev, details="factors")
                        series.append(row)
                        prev = row[0]
                return learner.update(
                    states, c, series, eps, law, 0.002, duration, term, reward
                )

            options = dict(
                scope=scope, replicas=2, seed=5, rate=1.0e-7, epochs=2, horizon=3
            )
            learner = MotorPPO(net, **options)
            report = step(learner)
            self.assertGreater(report["epochs_accepted"], 0)
            self.assertLessEqual(report["kl"], 0.025)
            self.assertTrue(all(v > 0 for v in report["change"].values()))
            self.assertEqual(len(trainable(learner.replay)) == 2, scope == "head")
            restore = MotorPPO(deepcopy(actor), **options)
            restore.restore(deepcopy(learner.state()))
            self.assertEqual(step(restore), step(learner))
            for x, y in zip(restore.replay.parameters(), learner.replay.parameters()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            MotorReplay(actor, "full", 2).begin(c[:3])
