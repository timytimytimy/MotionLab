"""Clock invariants without relying on a trained policy or reference assets."""

import argparse
import unittest

import torch

from motionlab.experiments.tracking import arguments, settings, tracking_clock
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.tasks.tracking import Clock, Match, transition
from motionlab.training.lattice import Lattice
from motionlab.training.online import gae
from tests.test_body_transformer import synthetic, restore


class TrackingClock(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(79)

    def test_early_reward_invariant_to_repartition_and_cuts_failure(self):
        scores = torch.tensor([[0.4, 1.0], [-0.2, 1.0], [900.0, 1.0], [600.0, 1.0]])
        failures = torch.tensor(
            [[False, False], [False, False], [True, False], [False, False]]
        )
        for ms in (40, 20, 10):
            clock = Clock(ms, True)
            active = torch.ones(2, dtype=torch.bool)
            rewards, costs = [], []
            for part, fail in zip(
                scores.split(clock.ticks), failures.split(clock.ticks), strict=True
            ):
                r, d, end = transition(
                    active,
                    fail,
                    torch.zeros_like(active),
                    Match(part, part, part),
                    clock=clock,
                )
                rewards.append(r)
                costs.append(d)
                active = active & ~end
            torch.testing.assert_close(sum(rewards), torch.tensor([-0.95, 1.0]))
            torch.testing.assert_close(sum(costs), torch.tensor([0.75, 1.0]))
            self.assertEqual(active.tolist(), [False, True])
            # Last value propagates by the same physical time for each partition.
            d = torch.stack(costs)[:, 1:]
            adv = gae(d * 0, d * 0, d, d.bool() & False, torch.ones(1), lam=1.0)
            self.assertAlmostEqual(float(adv[0]), 0.995, places=6)

    def test_default_no_score_or_lookahead_changes(self):
        p = argparse.ArgumentParser()
        arguments(p)

        def read(*extra):
            return settings(p.parse_args(["lib", "out", "--check", *extra]))

        old = read()
        self.assertNotIn("control_ms", vars(old))
        self.assertNotIn("early_feedback", vars(old))
        self.assertEqual(tracking_clock(old), Clock())
        self.assertEqual(
            tracking_clock(read("--early-feedback", "--control-ms", "20")),
            Clock(20, True),
        )
        with self.assertRaisesRegex(ValueError, "early-feedback"):
            read("--control-ms", "10")

    @torch.no_grad()
    def test_same_timestamp_history_raw_replay_and_compaction(self):
        for stride in (1, 2, 4):
            actor = BodyTransformer(
                synthetic(),
                rich=False,
                width=16,
                depth=1,
                heads=2,
                decoder_depth=1,
                target_shape=(10, 12),
                history_stride=stride,
            )
            policy = BodyActorCritic(
                actor, value_depth=1, sigma=0.1, lattice_learn="both"
            )
            x = torch.randn(18, 2, 20)
            ctx = actor.context(torch.randn(2, 6), x[0])
            goals = torch.randn(18, 2, 10, 12)
            spec = Lattice(0.5, stride)
            history, means, issued = None, [], []
            for t in range(len(x)):
                if t % stride == 0:
                    z = torch.randn(2, 16)
                y, _, history, _ = spec.step(
                    policy,
                    x[t],
                    actor.tracking(ctx, goals[t]),
                    history,
                    torch.randn(2, 3),
                    z,
                )
                issued.append(history.issued)
                means.append(y.mean)
            self.assertEqual(len(history.frames), 4 * stride)
            args = (x, actor.tracking(ctx, goals), torch.stack(issued))
            live = torch.arange(18)[:, None] < torch.tensor([18, 5])
            dense = spec.replay(policy, *args)
            compact = spec.replay(restore(policy), *args, live=live)
            for a, b in zip(dense, compact, strict=True):
                torch.testing.assert_close(a[live], b[live], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(
                dense.mean, torch.stack(means), atol=1e-6, rtol=1e-5
            )
            # An off-grid velocity cannot affect a later window. Previous actions
            # are independently replayed from the actual command history.
            alt = x.clone()
            if stride > 1:
                alt[-2, :, 10] += 0.5
                new = policy(alt, args[1], executed=args[2], start=17, stop=18)
                torch.testing.assert_close(
                    new.mean[0], dense.mean[-1], atol=1e-6, rtol=1e-5
                )
