"""Guard decision budgets, per-sample credit, and frozen-policy PPO equivalence."""

import argparse
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from motionlab.experiments.tracking import arguments, settings
from motionlab.infra.policy_execution import HeadExecution
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.tasks.tracking import Clock, Sample, Targets
from motionlab.tasks.tracking_rules import TrackingRules, imitation
from motionlab.training.actor_critic import Sequence, TrackingPPO
from motionlab.training.lattice import Lattice
from motionlab.training.window_ppo import prepare, update
from tests.test_body_transformer import synthetic


class DecisionTracking(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(713)

    def test_opt_in_only(self):
        parser = argparse.ArgumentParser()
        arguments(parser)

        def get(*flags):
            return settings(
                parser.parse_args(["refs", "out", "--updates", "1", *flags])
            )

        self.assertFalse(hasattr(get(), "decisions_per_batch"))
        with self.assertRaises(ValueError):
            get("--training-stop", "markers")
        a = get("--lattice-learn", "both", "--decisions-per-batch", "32")
        self.assertEqual(
            (a.reset_activation, a.training_stop, a.training_score),
            ("recruit", "strict", "match"),
        )

    def test_credit(self):
        r = TrackingRules(True, True, True)
        state = torch.ones(3, 20, dtype=torch.double)
        state[:, 4:7] = 0.0
        x = r.initial(state, 3)
        self.assertEqual(float(state[:, -3:].sum()), 9.0)
        self.assertEqual(float(x[:, -3:].sum()), 0.0)
        torch.testing.assert_close(x[:, :-3], state[:, :-3])
        zero = torch.zeros(3, 8, 3, dtype=torch.double)
        cmd = torch.zeros(3, 3, dtype=torch.double)
        goal = SimpleNamespace(points=zero, velocity=zero)
        self.assertTrue(
            torch.allclose(imitation(goal, goal, x, cmd), torch.ones(3, dtype=x.dtype))
        )
        actual = SimpleNamespace(points=zero.clone(), velocity=zero)
        actual.points[:, 1, 0] = torch.tensor([0.14, 0.151, 0.18], dtype=x.dtype)
        metrics = torch.ones(4, 3, 12)
        metrics[..., 11] = 0.0
        metrics[1, :, 8] = -0.1
        metrics[1, 2, 9] = 0.4
        result = r.outcome(
            torch.ones(3, dtype=torch.bool),
            metrics,
            torch.zeros(3, dtype=torch.bool),
            actual,
            goal,
            x,
            cmd,
            None,
        )
        score, duration, terminal, fail, distance = result
        self.assertEqual(terminal.tolist(), [False, True, True])
        self.assertEqual(fail.tolist(), terminal.tolist())
        self.assertEqual(duration.tolist(), [1, 1, 0.5])
        self.assertTrue(score[0] > score[1] > score[2] > 0)
        torch.testing.assert_close(
            score, 0.6 * torch.exp(-200 * distance.square() / 24) + 0.4
        )
        strict = TrackingRules().outcome(
            torch.ones(3, dtype=torch.bool),
            metrics,
            torch.zeros(3, dtype=torch.bool),
            actual,
            goal,
            x,
            cmd,
            SimpleNamespace(reward=score),
        )
        self.assertEqual(strict[0].tolist(), [-1.0, -1.0, -1.0])
        plan = Targets.__new__(Targets)
        plan.clock, plan.dense = Clock(), True
        plan.path = Sample(*(torch.arange(9)[:, None].expand(9, 3) for _ in range(5)))
        self.assertEqual(
            plan.at_stop(1, r.tick_failure(metrics)).peak.tolist(), [8, 8, 6]
        )

    def test_packed_and_monolithic(self):
        actor = BodyTransformer(
            synthetic(),
            rich=False,
            width=16,
            heads=2,
            depth=1,
            decoder_depth=1,
            max_frames=4,
            target_shape=(10, 12),
        )
        ac = BodyActorCritic(actor, value_depth=1, sigma=0.07, lattice_learn="both")
        packed = deepcopy(ac)
        exploration = Lattice(0.5)
        state = torch.randn(5, 4, 20)
        ctx = actor.context(torch.randn(4, 6), state[0])
        targets = torch.randn(5, 4, 10, 12)
        duration = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 0.25],
                [1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.5, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        terminal = torch.zeros_like(duration, dtype=torch.bool)
        terminal[1, 1] = terminal[3, 2] = terminal[1, 3] = True
        memory = None
        execution = HeadExecution(ac, "cpu", 3)
        with torch.no_grad():
            steps = []
            for t, s in enumerate(state):
                context = actor.tracking(ctx, targets[t])
                out, raw, memory, rows = exploration.step(
                    ac,
                    s,
                    context,
                    memory,
                    torch.randn(4, 3),
                    torch.randn(4, 16),
                    heads=execution.active(duration[t] > 0),
                )
                steps.append((memory.issued, raw, out.mean, out.std, out.value, rows))
            issued, raw, mean, std, value, rows = map(
                torch.stack, zip(*steps, strict=True)
            )
            seq = Sequence(
                state,
                actor.tracking(ctx, targets),
                issued,
                raw,
                mean,
                std,
                value,
                torch.randn(5, 4),
                duration,
                terminal,
                torch.randn(4),
                exploration,
                rows,
                exploration.snapshot(ac),
            )
        block = prepare(packed, seq)
        ref = TrackingPPO(ac).update(seq, 2)
        res = update(
            TrackingPPO(packed),
            [block],
            HeadExecution(packed, "cpu", 3),
            exploration,
            2,
        )
        self.assertEqual(res["decisions"], 13)
        self.assertEqual(res["accepted"], 2)
        for name in (
            "joint_kl",
            "value_before",
            "value_after",
            "lattice_share_after",
            "mean_reward",
            "clip_fraction",
        ):
            self.assertAlmostEqual(ref[name], res[name], places=5)
        for (key, p), q in zip(ac.named_parameters(), packed.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
            if key.endswith("attn.in_proj_bias"):
                # The common key bias translates every logit of a query by
                # the same constant and cancels in softmax. Its zero gradient
                # can acquire float32 roundoff which Adam normalizes.
                torch.testing.assert_close(
                    p.grad.chunk(3)[1],
                    torch.zeros_like(p.chunk(3)[1]),
                    atol=1e-7,
                    rtol=0,
                )
                torch.testing.assert_close(
                    q.grad.chunk(3)[1],
                    torch.zeros_like(q.chunk(3)[1]),
                    atol=1e-7,
                    rtol=0,
                )
                p, q = (torch.cat(v.chunk(3)[::2]) for v in (p, q))
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            one, two = seq.replay(ac), seq.replay(packed)
            for left, right in zip(one, two, strict=True):
                torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            prepare(packed, seq)
