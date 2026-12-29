"""Signal timing and finite episode boundaries must match in all three stages."""

import unittest
import torch
from motionlab.models.causal import ActionTransformer
from motionlab.training.sequences import predict, imitation


class CausalActions(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(123)
        self.a = ActionTransformer(
            torch.arange(12),
            torch.zeros(12),
            torch.ones(12),
            torch.zeros(6),
            torch.ones(6),
            5,
        )
        self.x = torch.randn(49, 3, 12)
        self.c = torch.randn(3, 6)
        self.u = torch.rand(49, 3, 5)
        self.ctx = self.a.context(self.c, self.x[0])

    @torch.no_grad()
    def test_action_lag_and_causality(self):
        a = self.a
        x = self.x.clone()
        u = self.u.clone()
        mean, h = a.sequence(x, self.ctx, executed=u)
        x[13:] += 3
        u[12:] = 1 - u[12:]
        other, _ = a.sequence(x, self.ctx, executed=u)
        torch.testing.assert_close(other[:13], mean[:13], rtol=0, atol=0)
        z, _ = a.sequence(self.x, self.ctx, executed=u)
        self.assertGreater(float((z[13] - mean[13]).abs().max()), 1e-5)
        u = self.u.clone()
        u[0] += 1
        z, _ = a.sequence(self.x, self.ctx, executed=u)
        torch.testing.assert_close(z[33:], mean[33:], rtol=0, atol=0)
        self.assertGreater(float((z[2] - mean[2]).abs().max()), 1e-7)
        b = ActionTransformer.restore(dict(a.record(), local_only=True))
        z1, _ = b.sequence(self.x, self.ctx, executed=self.u)
        z2, _ = b.sequence(self.x, self.ctx, executed=u)
        torch.testing.assert_close(z1[2:], z2[2:], rtol=0, atol=0)
        y, _ = a.sequence(
            self.x[:, :1], a.context(self.c[:1], self.x[0, :1]), executed=self.u[:, :1]
        )
        torch.testing.assert_close(y, mean[:, :1])

    @torch.no_grad()
    def test_live_replay_after_noise_and_reset(self):
        a = self.a
        mem = None
        controls = []
        means = []
        for i, obs in enumerate(self.x):
            mean, u, mem, _ = a.advance(
                obs, self.ctx, mem, 2 * torch.randn_like(self.u[0])
            )
            controls.append(u)
            means.append(mean)
            self.assertEqual(len(mem.tokens), min(32, i + 1))
        controls = torch.stack(controls)
        means = torch.stack(means)
        y, _ = a.sequence(self.x, self.ctx, executed=controls)
        torch.testing.assert_close(means, y, atol=5e-7, rtol=1e-5)
        chunk, _ = a.replay_window(self.x, self.ctx, controls, 34, 49)
        torch.testing.assert_close(means[34:], chunk)
        b = ActionTransformer.restore(a.record())
        y, mem = b(self.x[0], self.ctx)
        torch.testing.assert_close(y, means[0])
        self.assertEqual(len(mem.tokens), 1)

    def test_drop_command_keeps_memory(self):
        b = ActionTransformer.restore(dict(self.a.record(), use_action=False))
        m, _ = b.sequence(self.x, self.ctx, executed=self.u)
        z, _ = b.sequence(self.x, self.ctx, executed=1 - self.u)
        torch.testing.assert_close(m, z, atol=0, rtol=0)
        x = self.x.clone()
        x[4] += 1
        other, _ = b.sequence(x, self.ctx, executed=self.u)
        self.assertGreater(float((other[8] - m[8]).detach().abs().max()), 1e-6)

    def test_ppo_replays_applied_actions(self):
        from motionlab.training.recurrent_ppo import RecurrentPPO

        a = self.a
        m = None
        white = torch.randn_like(self.u)
        sigma = 0.003
        ctrl = []
        means = []
        with torch.no_grad():
            for i, x in enumerate(self.x):
                mu, cmd, m, _ = a.advance(x, self.ctx, m, noise=white[i] * sigma)
                ctrl.append(cmd)
                means.append(mu)
        learner = RecurrentPPO(a, 12, lr=5e-7, horizon=16, epochs=1)
        done = torch.zeros(self.x.shape[:2], dtype=torch.bool)
        done[-1] = True
        args = (
            self.x,
            self.c,
            self.x,
            torch.stack(means),
            white,
            sigma,
            torch.ones_like(done, dtype=torch.float32),
            done,
            torch.randn(*done.shape),
        )
        with self.assertRaises(ValueError):
            learner.update(*args)
        result = learner.update(*args, executed=torch.stack(ctrl))
        self.assertEqual(result["epochs_accepted"], 1)
        self.assertLessEqual(result["kl"], 0.025)
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in a.parameters()
            )
        )

    def test_labels_never_override_actions(self):
        mask = torch.ones(self.x.shape[:2], dtype=torch.bool)
        b = (self.x, self.x[0], self.c, self.u, mask, self.u)
        y = predict(self.a, b)
        other = (*b[:3], 1 - self.u, mask, self.u)
        torch.testing.assert_close(y, predict(self.a, other))
        imitation(self.a, other).backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in self.a.parameters()
            )
        )
