"""Guard the physical budget and the public head comparison, independently."""

import unittest
from unittest.mock import patch

import torch

from motionlab.infra.native import NativeWorld
from motionlab.training.actor_critic import Sequence
from motionlab.training.lattice import Lattice

from .startup import output_law
from .train_compare import BudgetEnd, BudgetWorld, pack


class ShortPanel(unittest.TestCase):
    def test_dense_kinesis_law_and_transformer_likelihood(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        stats = output_law(19, outputs=290, width=512)
        self.assertLess(stats["max_logp_error"], 1e-9)
        self.assertAlmostEqual(stats["shared_fraction"], 1 / 301, delta=0.0001)
        self.assertAlmostEqual(stats["clip_probability"], 0.318, delta=0.001)

    def test_budget_only_counts_active_ticks(self):
        world = object.__new__(BudgetWorld)
        world.lanes = 1
        world.left = 1
        with patch.object(NativeWorld, "step") as action:
            world.step(None, active=[False])
            self.assertEqual(world.left, 1)
            world.step(None, active=[True])
            self.assertEqual(world.left, 0)
            world.step(None, active=[False])
            with self.assertRaises(BudgetEnd):
                world.step(None, active=[True])
            self.assertEqual(action.call_count, 3)

    def test_pad_prefixes_does_not_leak_bootstrap(self):
        def item(n, reward):
            action = torch.full((n, 1, 2), 0.3)
            scalar = torch.zeros(n, 1)
            term = scalar.bool()
            term[-1] = n == 1
            ctx = (torch.ones(n, 1, 9) * reward, torch.ones(1, 1), torch.zeros(1, 1))
            return Sequence(
                action,
                ctx,
                action,
                action,
                action,
                action,
                scalar,
                scalar + reward,
                scalar + 1,
                term,
                torch.tensor([42.0]),
                Lattice(0.5, 4),
                torch.ones(n, 1, 2, 3),
            )

        x, y = item(1, -1.0), item(3, 1.0)
        batch = pack([x, y])
        live, ret, _ = batch.targets()
        self.assertEqual(live.tolist(), [[True, True], [False, True], [False, True]])
        torch.testing.assert_close(ret, torch.cat([x.targets()[1], y.targets()[1]]))
        self.assertEqual(batch.context[0][:, 0, 0].tolist(), [-1.0, 0.0, 0.0])
        self.assertEqual(batch.context[0][:, 1, 0].tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(batch.rows.shape, (3, 2, 2, 3))
        x.lattice_log = {"latent": torch.ones(3)}
        y.lattice_log = {"latent": torch.ones(3)}
        self.assertEqual(pack([x, y]).lattice_log["latent"].shape, (3,))
        y.lattice_log["latent"][0] = 0
        with self.assertRaisesRegex(ValueError, "Different Lattice scales"):
            pack([x, y])
        y.lattice = Lattice(0.5, 1)
        with self.assertRaises(ValueError):
            pack([x, y])
