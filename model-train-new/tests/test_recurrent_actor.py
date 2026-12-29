"""Policy causality, step/sequence equivalence, masks and unfrozen training."""

import unittest
import torch

from motionlab.infra.sequences import SequencePool
from motionlab.models.recurrent import MuscleGRU
from motionlab.training.sequences import imitation, fit_step, recurrent_call
from motionlab.training.recurrent_ppo import RecurrentPPO


class DirectActor(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        self.addCleanup(self.rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(7)
        self.actor = MuscleGRU(
            torch.arange(12),
            torch.zeros(12),
            torch.ones(12),
            torch.zeros(6),
            torch.ones(6),
            5,
        )
        self.x = torch.randn(7, 3, 12)
        self.c = torch.randn(3, 6)
        self.y = torch.rand(7, 3, 5)
        self.mask = torch.arange(7)[:, None] < torch.tensor([1, 4, 7])
        self.batch = (self.x, self.x[0], self.c, self.y, self.mask)

    def test_causal_and_bounded(self):
        model = self.actor
        ctx = model.context(self.c, self.x[0])
        mean, h = model.sequence(self.x, ctx)
        self.assertEqual(mean.shape, self.y.shape)
        self.assertTrue((mean >= 0).all() and (mean <= 1).all())
        a, b = recurrent_call(model, self.x, ctx, None, vectorized=False)
        torch.testing.assert_close(a, mean)
        torch.testing.assert_close(b, h)
        altered = self.x.clone()
        altered[3:] = 100.0
        alt, _ = model.sequence(altered, ctx)
        torch.testing.assert_close(alt[:3], mean[:3])
        one = MuscleGRU.restore(model.record())
        m, _ = one.sequence(self.x[3:], ctx, h[2])
        torch.testing.assert_close(m, mean[3:])
        single, _ = one.sequence(
            self.x[:, 1:2], one.context(self.c[1:2], self.x[0, 1:2])
        )
        torch.testing.assert_close(single, mean[:, 1:2])

    def test_mask_and_batch(self):
        pool = SequencePool(*self.batch)
        selected = pool.select(torch.tensor([2, 0, 0]))
        self.assertTrue(torch.equal(selected[0][:, 1], self.x[:, 0]))
        with self.assertRaises(ValueError):
            SequencePool(*self.batch[:-1], torch.zeros_like(self.mask))
        expected = imitation(self.actor, self.batch)
        modified = self.y.clone()
        modified[~self.mask] = 123.0
        torch.testing.assert_close(
            expected, imitation(self.actor, (*self.batch[:3], modified, self.mask))
        )
        step = imitation(self.actor, self.batch, vectorized=False)
        torch.testing.assert_close(expected, step)
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        fit_step(self.actor, optimizer, self.batch)
        self.assertTrue(
            all(
                p.grad is not None and p.grad.norm() > 0
                for p in self.actor.parameters()
            )
        )

    def test_on_policy_updates_and_resume(self):
        model = self.actor
        idx = torch.arange(7)[:, None]
        terminal = idx == torch.tensor([0, 3, 6])
        dt = self.mask.float()
        dt[terminal] = 0.25
        r = torch.randn_like(dt)
        with torch.no_grad():
            y, _ = model.sequence(self.x, model.context(self.c, self.x[0]))
        trainer = RecurrentPPO(model, 12, lr=1e-5, epochs=1, horizon=3)
        result = trainer.update(
            self.x, self.c, self.x, y, torch.randn_like(y), 0.02, dt, terminal, r
        )
        self.assertEqual(result["decisions"], 12)
        self.assertEqual(result["epochs_accepted"], 1)
        self.assertTrue(all(v > 0 for v in result["change"].values()))
        self.assertLessEqual(result["kl"], 0.025)
        other = RecurrentPPO(MuscleGRU.restore(model.record()), 12)
        other.restore(trainer.state())
        torch.testing.assert_close(other.critic(self.x), trainer.critic(self.x))
        with self.assertRaises(ValueError):
            trainer.update(
                self.x[:3],
                self.c,
                self.x,
                y,
                torch.randn_like(y),
                0.02,
                dt,
                terminal,
                r,
            )


if __name__ == "__main__":
    unittest.main()
