"""Validation for the initial-distribution probe. No training or new rollouts."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from tests.test_body_transformer import synthetic

from .activation_audit import groups
from .kinesis_probe import Frozen, direct, matrix, standing


class TestReset(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(15)

    def test_signed_gaussian_and_generator_isolation(self):
        state = torch.get_rng_state()
        w = matrix(8)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(w.shape, (354, 512))
        x = torch.rand(4, 354)
        white = torch.randn_like(x)
        z = torch.randn(4, 512)
        signed = 2 * x - 1 + white + z @ w.T
        issued = direct(x, white, z, w).clamp(0, 1)
        torch.testing.assert_close(
            issued, (signed.clamp(-1, 1) + 1) / 2, rtol=0, atol=0
        )
        torch.testing.assert_close(direct(x, white), x + white / 2)
        variance = w.square().sum(1).mean().item()
        self.assertAlmostEqual(variance, 1 / 300, delta=0.00005)

    @torch.no_grad()
    def test_redraw_per_decision_no_actor_change(self):
        actor = BodyTransformer(
            synthetic(), rich=False, width=16, heads=2, depth=1, decoder_depth=1
        )
        policy = BodyActorCritic(actor, value_depth=1).eval()
        with torch.no_grad():
            prior = {k: v.clone() for k, v in policy.state_dict().items()}
        w = matrix(3)[:3]
        probe = Frozen(policy, w, 31)
        latent = torch.Generator().manual_seed(1000031)
        state = torch.randn(3, 20)
        ctx = actor.context(torch.randn(3, 6), state)
        memory = None
        for _ in range(3):
            z = torch.randn(3, 512, generator=latent)
            eps = torch.randn(3, 3)
            base = policy.advance(state, ctx, memory)[0]
            pred, raw, memory = probe.advance(state, ctx, memory, white=eps)
            torch.testing.assert_close(pred.mean, base.mean, rtol=0, atol=0)
            torch.testing.assert_close(
                raw, direct(base.mean, eps, z, w), rtol=0, atol=0
            )
            self.assertTrue(torch.equal(memory.issued, raw.clamp(0, 1)))
        for key, x in policy.state_dict().items():
            torch.testing.assert_close(x, prior[key], rtol=0, atol=0)

    def test_exclude_other_phases_and_splits(self):
        source = SimpleNamespace(
            starts=[
                SimpleNamespace(clip=i, phase=phase, step=phase)
                for i in range(18)
                for phase in range(2)
            ],
            rows=[{"case": {"split": "train"}} for i in range(18)],
        )
        self.assertEqual(len(standing(source).starts), 18)
        self.assertEqual(len(source.starts), 36)
        source.rows[0]["case"]["split"] = "test"
        with self.assertRaises(ValueError):
            standing(source)

    def test_fixed_knee_assignment(self):
        a = np.zeros((4, 6))
        a[:, 2] = [0.01, -0.02, 0, 1e-10]
        a[:, 3] = [0, 0, 0.01, -0.03]
        found = {(s, k): idx.tolist() for _, s, k, idx in groups(a)}
        self.assertEqual(
            found,
            {
                ("r", "flex"): [0],
                ("r", "extend"): [1],
                ("l", "flex"): [2],
                ("l", "extend"): [3],
            },
        )

    @torch.no_grad()
    def test_compact_preserves_still_live_commands_and_histories(self):
        from .kinesis_phases import Compact

        actor = BodyTransformer(
            synthetic(),
            rich=False,
            width=16,
            heads=2,
            depth=1,
            decoder_depth=1,
            max_frames=3,
        )
        policy = BodyActorCritic(actor, value_depth=1, sigma=0.02).eval()
        world = SimpleNamespace(alive=torch.ones(3, dtype=torch.bool))
        compact = Compact(policy, world)
        rows = matrix(37)[:3]
        x0 = torch.randn(3, 20)
        base = actor.context(torch.randn(3, 6), x0)
        for w in (None, rows):
            a, b = [Frozen(p, w, 18) for p in (policy, compact)]
            ca = cb = None
            for i in range(3):
                x = x0 if i == 0 else torch.randn_like(x0)
                world.alive = torch.arange(3) >= i
                eps = torch.randn(3, 3)
                _, u, ca = a.advance(x, base, ca, white=eps)
                _, v, cb = b.advance(x, base, cb, white=eps)
                torch.testing.assert_close(u[i:], v[i:], atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(
                    ca.issued[i:], cb.issued[i:], atol=1e-6, rtol=1e-6
                )

    def test_only_compare_matched_physical_frames(self):
        from .kinesis_phases import aggregate, PHASES
        from .kinesis_probe import ARMS

        rows, moves = [], []
        for stage in PHASES[1:]:
            for i, arm in enumerate(ARMS, 1):
                key = dict(seed=1, slot=2, phase=stage, index=3, stream=4, arm=arm)
                rows.append(
                    dict(
                        **key,
                        mean_base=0.4,
                        ticks=i * 4,
                        first_rms=0.1,
                        clipped=0.0,
                        first_reward=0.1,
                        total_reward=0.1 * i,
                        matches=0.2 * i,
                        tracked=i,
                        survived40=True,
                        survived80=i == 2,
                        survived160=False,
                        failed=False,
                    )
                )
                for step in range(i):
                    moves.append(
                        dict(
                            **key,
                            decision=step + 1,
                            err_mm=100 if step == 1 else 10 - i,
                            score=0.2,
                            direction=0.8,
                        )
                    )
        result = aggregate(rows, moves)["all"]
        self.assertEqual(result["kinesis"]["tracked"], 8)
        self.assertEqual(
            result["paired"]["common_err_mm"], dict(n=4, up=0, down=4, mean=-1.0)
        )
        self.assertEqual(result["paired"]["survived80"]["up"], 4)
        rows[1]["slot"] = 3
        with self.assertRaisesRegex(RuntimeError, "Unpaired"):
            aggregate(rows, moves)
