"""Cross-check causal noise likelihoods independently of the simulator."""

import argparse
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from torch.distributions import MultivariateNormal, kl_divergence

from motionlab.experiments.tracking import arguments, settings
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.training.actor_critic import Sequence, TrackingPPO
from motionlab.training.lattice import Lattice, draw, feature_rows
from tests.test_body_transformer import restore, synthetic


class LatentNoise(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(42)

    def test_block_joint_likelihood_and_gradient_match_dense_integral(self):
        # Full-block Gaussian integration as a separate reference, with different
        # lengths across lanes, last incomplete block and contemporaneous noise.
        for period in (1, 2, 4):
            with self.subTest(period=period):
                exp = Lattice(0.5, period)
                shape = (7, 3, 5)
                loc = torch.randn(*shape, dtype=torch.double, requires_grad=True)
                std = torch.rand_like(loc).add(0.1).requires_grad_()
                h = torch.randn(*shape, 3, dtype=torch.double, requires_grad=True)
                rows = exp.rows(h)
                raw = torch.randn_like(loc)
                live = torch.arange(7)[:, None] < torch.tensor([7, 1, 4])
                dist = exp.law(loc, std, rows, raw, live)
                cond = dist.log_prob(raw[live]).sum()
                dense = 0.0
                for lane, length in enumerate([7, 1, 4]):
                    for i in range(0, length, period):
                        block = (slice(i, min(i + period, length)), lane)
                        scale = std[block].flatten()
                        w = rows[block].flatten(0, 1) * scale[:, None]
                        cov = 0.5 * (w @ w.T + torch.diag(scale.square()))
                        law = MultivariateNormal(loc[block].flatten(), cov)
                        dense = dense + law.log_prob(raw[block].flatten())
                torch.testing.assert_close(cond, dense, rtol=1e-10, atol=1e-10)
                torch.testing.assert_close(
                    torch.autograd.grad(cond, (loc, std, h), retain_graph=True),
                    torch.autograd.grad(dense, (loc, std, h)),
                    rtol=1e-9,
                    atol=1e-9,
                )

    def test_covariance_residual_and_marginal_std(self):
        # Negative, positive and zero dot products, including zero-variance row.
        rows = feature_rows(
            torch.tensor([[1.0, 0.0], [-2.0, 0.0], [3.0, 0.0], [0.0, 0.0]])
        )
        n = 32000
        mean = torch.zeros(n, 4)
        std = torch.ones_like(mean) * 0.2
        white = torch.randn_like(mean)
        raw = draw(mean, std, rows.expand(n, -1, -1), white, torch.randn(n, 2), 0.5)
        target = torch.tensor(
            [[1, -0.5, 0.5, 0], [-0.5, 1, -0.5, 0], [0.5, -0.5, 1, 0], [0, 0, 0, 1]]
        )
        torch.testing.assert_close(torch.cov(raw.T) / 0.04, target, atol=0.025, rtol=0)
        self.assertTrue(
            torch.equal(draw(mean, std, None, white, None, 0), mean + std * white)
        )
        with self.assertRaises(ValueError):
            draw(mean, std, rows.expand(n, -1, -1), white, torch.randn(2), 0.5)

    def test_causal_prefix_and_exact_kl(self):
        spec = Lattice(0.6, 4, True)
        shape = (5, 2, 4)
        loc = torch.randn(*shape)
        std = torch.rand_like(loc) + 0.1
        rows = spec.rows(torch.randn(*shape, 3))
        raw = torch.randn_like(loc)
        live = torch.ones(5, 2, dtype=torch.bool)
        base = spec.law(loc, std, rows, raw, live)
        changed = raw.clone()
        changed[2, 0] += 10
        alt = spec.law(loc, std, rows, changed, live)
        diff = kl_divergence(base, alt).reshape(5, 2) > 1e-8
        self.assertEqual(diff.nonzero().tolist(), [[3, 0]])
        other = spec.law(loc + 0.1, std * 0.9, rows.flip(-2), raw, live)

        def full(d):
            return MultivariateNormal(d.mean, d.covariance_matrix)

        torch.testing.assert_close(
            kl_divergence(base, other),
            kl_divergence(full(base), full(other)),
            rtol=1e-8,
            atol=1e-8,
        )

    def test_actor_is_unchanged_and_ppo_accepts_clipped_replay(self):
        actor = BodyTransformer(
            synthetic(),
            rich=False,
            width=16,
            heads=2,
            depth=1,
            decoder_depth=1,
            max_frames=3,
            target_shape=(10, 12),
        )
        ac = BodyActorCritic(actor, value_depth=1, sigma=0.5)
        original = restore(ac)
        x = torch.randn(5, 2, 20)
        ctx = actor.context(torch.randn(2, 6), x[0])
        targets = torch.randn(5, 2, 10, 12)
        exploration = Lattice(0.5, 4, True)
        memory = None
        steps = []
        with torch.no_grad():
            for t in range(5):
                g = actor.tracking(ctx, targets[t])
                expected = original.advance(x[t], g, memory)[0]
                if t % 4 == 0:
                    z = torch.randn(2, 16)
                o, r, memory, rows = exploration.step(
                    ac, x[t], g, memory, torch.randn(2, 3), z
                )
                torch.testing.assert_close(o, expected, atol=0, rtol=0)
                steps.append((memory.issued, r, o.mean, o.std, o.value, rows))
            issued, raw, mean, std, val, rows = [
                torch.stack(v) for v in zip(*steps, strict=True)
            ]
            self.assertFalse(torch.equal(issued, raw))
            duration = torch.tensor(
                [[1.0, 1.0], [1.0, 0.5], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
            )
            term = torch.zeros_like(duration, dtype=torch.bool)
            term[1, 1] = True
            seq = Sequence(
                x,
                actor.tracking(ctx, targets),
                issued,
                raw,
                mean,
                std,
                val,
                torch.randn(5, 2),
                duration,
                term,
                torch.zeros(2),
                exploration,
                rows,
            )
        stats = TrackingPPO(ac).update(seq, 1)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["decisions"], 7)
        self.assertLess(stats["replay_error"], 1e-4)
        self.assertLessEqual(stats["joint_kl"], 0.025)
        self.assertEqual(original.state_dict().keys(), ac.state_dict().keys())
        self.assertFalse(
            torch.equal(ac.actor.excitation.weight, original.actor.excitation.weight)
        )
        self.assertTrue(ac.actor.decoder[0].linear1.weight.grad.isfinite().all())
        self.assertGreater(ac.actor.decoder[0].linear1.weight.grad.norm().item(), 0)

    def test_opt_in_only_and_legacy_resume(self):
        parser = argparse.ArgumentParser()
        arguments(parser)
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ["library", tmp, "--updates", "2"]
            old = settings(parser.parse_args(cmd))
            self.assertFalse(any(k.startswith("lattice") for k in vars(old)))
            for bad in (
                ["--lattice-period", "4"],
                ["--lattice-share", "1"],
                ["--lattice-share", "0.5", "--lattice-period", "0"],
            ):
                with self.assertRaises(ValueError):
                    settings(parser.parse_args(cmd + bad))
            new = settings(
                parser.parse_args(
                    cmd
                    + [
                        "--lattice-share",
                        ".5",
                        "--lattice-period",
                        "4",
                        "--lattice-center",
                    ]
                )
            )
            self.assertEqual(
                (new.lattice_share, new.lattice_period, new.lattice_center),
                (0.5, 4, True),
            )
            for cfg in [old, new]:
                (Path(tmp) / "config.json").write_text(
                    json.dumps({"options": vars(cfg)})
                )
                self.assertEqual(settings(parser.parse_args(cmd + ["--resume"])), cfg)

    @unittest.skipUnless(
        os.getenv("MOTIONLAB_TRACKING_LIBRARY") and os.getenv("MOTIONLAB_FLEX_ARCHIVE"),
        "provide reviewed references and donor",
    )
    @torch.no_grad()
    def test_native_next_sample_after_restoring_both_noise_streams(self):
        from motionlab.evaluation.atg_preview import TRACK
        from motionlab.experiments.tracking import Library, Session, verify_snapshot
        from motionlab.infra.landmarks import Landmarks
        from motionlab.infra.native import NativeWorld
        from motionlab.tasks.tracking import Targets
        from motionlab.training.tracking_rollout import rollout

        parser = argparse.ArgumentParser()
        arguments(parser)
        opt = settings(
            parser.parse_args(
                [
                    "library",
                    "scratch",
                    "--updates",
                    "2",
                    "--lanes",
                    "2",
                    "--slots",
                    "0",
                    "9",
                    "--threads",
                    "1",
                    "--device",
                    "native",
                    "--lattice-share",
                    "0.5",
                    "--lattice-period",
                    "4",
                    "--lattice-center",
                ]
            )
        )
        lib = Library(
            Path(os.environ["MOTIONLAB_TRACKING_LIBRARY"]),
            Path(os.environ["MOTIONLAB_FLEX_ARCHIVE"]),
            opt,
        )
        world = NativeWorld(lib.unique[0], 2, 1, subjects=(lib.unique, lib.ids))
        self.addCleanup(world.close)
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        starts = [
            next(s for s in lib.starts if s.clip == i and s.phase == 1)
            for i in range(2)
        ]
        plan = Targets(world, lib.clips, starts, 3)

        def sample(s):
            return rollout(
                s.policy,
                reader,
                plan,
                torch.as_tensor(lib.weight),
                rng=s.white,
                latent_rng=s.latent_rng,
                lattice=s.lattice,
            ).batch

        device = torch.device("cpu")
        first = Session(lib, opt, device)
        initial = sample(first)
        saved = deepcopy(first.record({}))
        verify_snapshot(saved, {}, first, lib, device)
        second = Session(lib, opt, device, saved)
        one, two = sample(first), sample(second)
        self.assertFalse(torch.equal(initial.raw[0], one.raw[0]))
        self.assertGreaterEqual(len(one.raw), 2)
        for key in ("raw", "issued", "rows", "value", "duration", "reward"):
            torch.testing.assert_close(
                getattr(one, key), getattr(two, key), rtol=0, atol=0
            )
        del saved["latent_rng"]
        with self.assertRaisesRegex(ValueError, "law mismatch"):
            Session(lib, opt, device, saved)
