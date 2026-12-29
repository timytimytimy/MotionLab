"""Compare identical first commands, references and native feedback clocks."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.experiments.tracking import Library
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.tasks.tracking import Targets
from motionlab.training.lattice import Lattice
from motionlab.training.tracking_rollout import rollout

from .compare import ARMS, DONOR, LIBRARY, describe, options, schedule
from .prefix import pairs


def setup(arm):
    return options(
        SimpleNamespace(arm=arm, seed=7, updates=4, epochs=2, out=Path("unused"))
    )


class Panel(unittest.TestCase):
    def test_reward_order_only_within_same_start(self):
        group = [
            {
                "seed": 7,
                "slot": 3,
                "draw": i,
                "score_10": i,
                "reward": -i,
                "first_limit_ms": time,
                "valid": (time - 1) // 10,
            }
            for i, time in enumerate((18, 18, 20, 22))
        ]
        result = pairs(group + [{**r, "slot": 4} for r in group])
        self.assertEqual(result["time_tied"], 2)
        self.assertEqual(result["score_10_later"], 10)
        self.assertEqual(result["reward_cross_earlier"], 6)
        with self.assertRaises(ValueError):
            pairs(group[:3] + [group[0]])

    def test_stratified_deck(self):
        lib = SimpleNamespace(
            starts=[
                SimpleNamespace(clip=i, phase=p)
                for i in range(10)
                for p in range(5)
                if (i, p) != (3, 3)
            ]
        )
        standing = set()
        for step in range(4):
            q = schedule(lib, step, 0, np.random.default_rng(step))
            self.assertEqual(sorted(s.clip for s in q[:10]), list(range(10)))
            self.assertEqual(
                np.bincount([s.phase for s in q]).tolist(), [4, 4, 5, 5, 2]
            )
            standing.update(s.clip for s in q if not s.phase)
        self.assertEqual(standing, set(range(10)))

    @unittest.skipUnless(os.getenv("MOTIONLAB_CLOCK_PILOT"), "requires pilot and donor")
    @torch.no_grad()
    def test_exact_clocks_and_physics(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        lib = Library(LIBRARY, DONOR, setup("B"))
        describe(lib, 7)
        m = lib.unique[0]
        world = NativeWorld(
            m,
            len(lib.models),
            1,
            subjects=(lib.unique, [lib.unique.index(m) for m in lib.models]),
        )
        self.addCleanup(world.close)
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        starts = [s for s in lib.starts if s.phase == 0]
        weight = torch.as_tensor(
            [-m.opt.gravity[2] * m.body_subtreemass[1] for m in lib.models]
        )
        samples = {}
        for arm in ARMS:
            args = setup(arm)
            from motionlab.experiments.tracking import tracking_clock

            clock = tracking_clock(args)
            plan = Targets(world, lib.clips, starts, clock.stride, clock=clock)
            actor = lib.fresh(args)
            batch = rollout(
                actor,
                reader,
                plan,
                weight,
                rng=torch.Generator().manual_seed(78),
                latent_rng=torch.Generator().manual_seed(79),
                lattice=Lattice(0.5, clock.stride),
            )
            samples[arm] = batch
            self.assertTrue(torch.equal(batch.batch.raw[0], samples["A"].batch.raw[0]))
            torch.testing.assert_close(
                batch.metrics[0], samples["A"].metrics[0], atol=0, rtol=0
            )
            for i, ref in enumerate(lib.clips):
                torch.testing.assert_close(
                    plan.at(clock.stride).points[i], torch.as_tensor(ref.points[1])
                )
                if arm != "A":
                    torch.testing.assert_close(
                        plan.at(0, 1).points[i], torch.as_tensor(ref.feedback[0][1])
                    )
        a, b = samples["A"], samples["B"]
        torch.testing.assert_close(a.metrics, b.metrics, atol=0, rtol=0)
        for key in ("issued", "duration", "terminal"):
            torch.testing.assert_close(
                getattr(a.batch, key), getattr(b.batch, key), atol=0, rtol=0
            )
        self.assertFalse(torch.equal(a.batch.reward, b.batch.reward))
