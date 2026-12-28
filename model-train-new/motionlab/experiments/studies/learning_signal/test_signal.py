"""Deterministic tests of the new signals independent of the physics solver."""

import unittest
from types import SimpleNamespace

import torch

from motionlab.data.cohort import labels, original, partitions, training
from motionlab.infra.layout import assigned_layout
from motionlab.training.ppo import surrogate

from .audit import layouts
from .coverage import assignments, roster
from .critic import (
    ACTIONS,
    HORIZONS,
    MEMORY,
    OBS,
    Estimator,
    current,
    ends,
    future_targets,
    gae,
    prediction_loss,
    rewards,
)
from .noise import Innovations
from .protocol import TARGET


class Credit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_failure_action_is_paid_once(self):
        active = torch.tensor([[True, True], [True, True], [False, True]])
        reward = torch.tensor([[1.0, 0.0], [2.0, 3.0], [1e9, 2.0]])
        value = torch.tensor([[1.0, 1.0], [2.0, 1.0], [1e9, 0.0]])
        adv, mc = gae(reward, value, active, gamma=0.5, lam=0.5)
        torch.testing.assert_close(
            adv, torch.tensor([[1.0, 0.125], [0.0, 2.5], [0.0, 2.0]])
        )
        torch.testing.assert_close(
            mc, torch.tensor([[2.0, 2.0], [2.0, 4.0], [0.0, 2.0]])
        )
        self.assertEqual(ends(active).sum(0).tolist(), [1, 1])
        _, boot = gae(
            reward,
            value,
            active,
            truncated=torch.tensor([True, False]),
            bootstrap=torch.tensor([4.0, 1e6]),
            gamma=0.5,
            lam=0.5,
        )
        torch.testing.assert_close(
            boot - mc, torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]])
        )
        with self.assertRaises(ValueError):
            gae(reward, value, active.flip(0))

    def test_credit_does_not_read_failed_suffix(self):
        data = torch.zeros(9, 2, 12)
        data[:4, 0, 2] = 30.0
        data[4:, 0, 2] = 10000.0
        active = torch.tensor([[True, True], [True, True], [False, True]])
        o = {"valid": torch.tensor([4, 9]), "score": torch.tensor([0.2, 1.1])}
        b = SimpleNamespace(outcome=o, active=active)
        r = rewards(b, data)
        self.assertAlmostEqual(float(r[1, 0]), -0.025, places=5)
        self.assertAlmostEqual(float(r[2, 1]), 0.55, places=5)
        data[4:, 0].fill_(-1e5)
        torch.testing.assert_close(r, rewards(b, data))

    def test_pre_action_privileged_view(self):
        y = torch.randn(15, 3, 12)
        base = current(y)
        self.assertEqual(base.shape, (4, 3, 8))
        self.assertTrue((base[0, :, :-1] == 0).all())
        y[8:] += 100000
        torch.testing.assert_close(current(y)[:3], base[:3])

    def test_true_command_targets_no_padding_or_cross_reset(self):
        z = torch.arange(8.0)[:, None, None].expand(8, 2, 1).clone()
        active = torch.arange(8)[:, None] < torch.tensor([4, 8])[None, :]
        z[~active] = 9000
        dz, m = future_targets(z, active)
        self.assertEqual(m.sum(0).tolist(), [[3, 1, 0], [7, 5, 2]])
        self.assertTrue((dz[~m] == 0).all())
        for j, k in enumerate(HORIZONS):
            self.assertTrue((dz[:, :, j][m[:, :, j]] == k).all())

    def test_conditional_likelihood_and_replay_seam(self):
        basis = torch.tensor([[1.0], [0.0]], dtype=torch.double)
        process = Innovations(160, basis)
        white = torch.randn(5, 2, 2, dtype=torch.double)
        eps = torch.stack([process.draw(i, w) for i, w in enumerate(white)])
        torch.testing.assert_close(process.whiten(eps), white)
        torch.testing.assert_close(process.whiten(eps[3:], eps[2:3]), white[3:])
        mu = torch.randn_like(white) * 0.05
        d = process.whiten(mu)
        _, kl, _ = surrogate(d, torch.zeros_like(d), white, 1.0, torch.ones(5, 2))
        idx = torch.arange(5)
        time = process.rho ** (idx[:, None] - idx).abs().double()
        cov = torch.kron(time, torch.diag(torch.tensor([1.5, 0.5], dtype=torch.double)))
        base = torch.distributions.MultivariateNormal(
            torch.zeros(10, dtype=torch.double), cov
        )
        for k in range(2):
            sample = eps[:, k].flatten()
            expected = base.log_prob(sample - mu[:, k].flatten()) - base.log_prob(
                sample
            )
            actual = (d[:, k] * white[:, k]).sum() - kl[:, k].sum()
            torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            Innovations(100, basis, share=1)

    def test_head_gradient_and_checkpoint(self):
        est = Estimator("forecast", "cpu", 7)
        x = torch.randn(3, 633, requires_grad=True)
        self.assertTrue((est.critic(x.detach()) == 0).all())
        est.critic(x.detach()).sum().backward()
        self.assertIsNone(x.grad)
        est.opt.step()
        est.pred.requires_grad_(False)
        h = torch.randn(3, MEMORY, requires_grad=True)
        cmd = torch.randn(3, ACTIONS).clamp(0, 1)
        label = torch.randn(3, 3, OBS)
        mask = torch.tensor(
            [[True, False, False], [True, True, True], [False, False, False]]
        )
        err = prediction_loss(est.pred, h, cmd, label, mask)
        err.sum().backward()
        self.assertGreater(float(h.grad[:2].abs().sum()), 0.0)
        self.assertEqual(float(h.grad[2].abs().sum()), 0.0)
        self.assertTrue(all(p.grad is None for p in est.pred.parameters()))
        restored = Estimator("forecast", "cpu", 73)
        restored.load_state_dict(est.state_dict())
        torch.testing.assert_close(restored.critic(x), est.critic(x))
        torch.testing.assert_close(restored.rng.get_state(), est.rng.get_state())
        self.assertEqual(len(restored.opt.state), len(est.opt.state))
        with self.assertRaises(ValueError):
            Estimator("value", "cpu", 7).load_state_dict(est.state_dict())

    def test_old_starts_are_aligned_with_the_correct_body(self):
        meta = {"conditions": labels(original())}
        plan = training(meta["conditions"], 256)
        names = labels(plan)
        kept = {k for k in names[:95] if k != TARGET}
        kept = set(sorted(kept)[:94])
        original_plan, selected = roster(meta, kept)
        self.assertEqual(plan, original_plan)
        self.assertEqual(set(labels(selected)), kept | {TARGET})
        row = assignments(names, kept)
        bodies, (order,) = assigned_layout(plan, 256, row)
        expanded = [j for j, (_, ww) in enumerate(plan) for _ in ww]
        self.assertEqual(bodies, [expanded[k] for k in order])
        self.assertEqual([names[i] for i in order[::8]], [TARGET] * 32)
        self.assertEqual({names[i] for i in order if names[i] != TARGET}, kept)
        self.assertEqual(sum(names[i] == TARGET for i in order), 32)
        for bad in ([0, -1], [2, 256], [1.1, 2], [[0], [1]], [0]):
            with self.assertRaises(ValueError):
                assigned_layout(plan, 2, bad)

    def test_fresh_conditions_are_outside_all_training_and_blind(self):
        split = partitions()
        chosen = [s for s in split["additional"] if TARGET in labels([s])]
        self.assertEqual(len(chosen), 1)
        actual = labels(layouts(chosen))
        self.assertEqual(len(actual), 548)
        other = {k for name, v in split.items() for k in labels(v)}
        self.assertTrue(set(actual[528:]).isdisjoint(other))
        for key in ("blind", "blind_broad", "blind_extreme"):
            self.assertTrue(set(labels(split[key])).isdisjoint(actual))


if __name__ == "__main__":
    unittest.main()
