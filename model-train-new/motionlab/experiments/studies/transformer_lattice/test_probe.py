"""Check the frozen exploration probe against the training sampler, without PPO."""

import argparse
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from motionlab.experiments.settings import defaults
from motionlab.experiments.tracking import Library
from motionlab.models.body_transformer import BodyActorCritic, BodyTransformer
from motionlab.tasks.tracking import Targets
from motionlab.training.lattice import Lattice
from motionlab.training.tracking_rollout import rollout
from tests.test_body_transformer import synthetic

from .probe import Meter, PairedSampler, feature_stats
from .screen import environment


class TestProbe(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(12)

    def test_feature_stats(self):
        x = torch.eye(3)[None]
        one = feature_stats(x)
        self.assertAlmostEqual(float(one["participation_rank"]), 3.0)
        self.assertAlmostEqual(float(one["pc1_fraction"]), 1 / 3)
        self.assertAlmostEqual(float(one["mean_offdiag_cos"]), 0.0)
        common = feature_stats(x[:, :1].expand_as(x))
        self.assertAlmostEqual(float(common["common_fraction"]), 1.0)
        self.assertAlmostEqual(float(common["participation_rank"]), 1.0)

    @torch.no_grad()
    def test_exact_paired_draws_and_time_on_first_and_later_blocks(self):
        actor = BodyTransformer(
            synthetic(),
            rich=False,
            width=16,
            heads=2,
            depth=1,
            decoder_depth=1,
            max_frames=2,
            target_shape=(10, 12),
        )
        model = BodyActorCritic(actor, value_depth=1, sigma=0.1).eval()
        world = SimpleNamespace(alive=torch.ones(3, dtype=torch.bool))
        sampler = PairedSampler(model, world)
        x = torch.randn(6, 3, 20, dtype=torch.float64)
        goal = torch.randn(6, 3, 10, 12)
        base = actor.context(torch.randn(3, 6), x[0])
        for centered in (False, True):
            for period in (1, 4):
                stream = 37
                sampler.reset(1, 0.5, period, stream, centered)
                noise = torch.Generator().manual_seed(1000000 + stream)
                lat = Lattice(0.5, period, centered)
                histories = [None, None]
                for index in range(6):
                    fresh = torch.randn((3, 16), generator=noise)
                    if index % period == 0:
                        z = fresh
                    white = torch.randn((3, 3), dtype=torch.float64)
                    ctx = actor.tracking(base, goal[index])
                    _, a, histories[0] = sampler.advance(
                        x[index], ctx, histories[0], white=white
                    )
                    _, b, histories[1], _ = lat.step(
                        model, x[index], ctx, histories[1], white.float(), z
                    )
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    torch.testing.assert_close(
                        histories[0].issued, histories[1].issued, rtol=0, atol=0
                    )
        with self.assertRaisesRegex(ValueError, "new reset"):
            sampler.advance(x[1], ctx, None, white=white)

    @unittest.skipUnless(
        os.getenv("MOTIONLAB_TRACKING_LIBRARY") and os.getenv("MOTIONLAB_FLEX_ARCHIVE"),
        "provide the reviewed v2 library and donor",
    )
    @torch.no_grad()
    def test_native_compact_vs_production(self):
        args = argparse.Namespace(
            **dict(defaults["track"], threads=1, lanes=2, slots=[0, 9], sigma=0.10)
        )
        lib = Library(
            Path(os.environ["MOTIONLAB_TRACKING_LIBRARY"]),
            Path(os.environ["MOTIONLAB_FLEX_ARCHIVE"]),
            args,
        )
        reader, weight = environment(lib, Meter)
        self.addCleanup(reader.world.close)
        plan = Targets(reader.world, lib.clips, lib.starts, 4)
        policy = lib.fresh(args).eval()
        sampler = PairedSampler(policy, reader.world)
        for lat in (None, Lattice(0.5, 1), Lattice(0.5, 4, True)):
            stream = 91
            sampler.reset(
                1,
                lat.share if lat else 0,
                lat.period if lat else 1,
                stream,
                lat.center if lat else False,
            )
            reference = rollout(
                policy,
                reader,
                plan,
                weight,
                rng=torch.Generator().manual_seed(stream),
                lattice=lat,
                latent_rng=torch.Generator().manual_seed(1000000 + stream),
            )
            observed = rollout(
                sampler, reader, plan, weight, rng=torch.Generator().manual_seed(stream)
            )
            a, b = reference.batch, observed.batch
            self.assertTrue(torch.equal(a.duration, b.duration))
            self.assertTrue(torch.equal(a.terminal, b.terminal))
            live = a.duration > 0
            for name in ("issued", "raw", "mean", "value", "reward"):
                torch.testing.assert_close(
                    getattr(a, name)[live], getattr(b, name)[live], rtol=1e-5, atol=1e-5
                )
