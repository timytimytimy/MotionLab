"""Opt-in checks with two screened references. No optimization or training split changes."""

import argparse
import os
from pathlib import Path
import unittest
import torch

from motionlab.data.tracking import partition
from motionlab.evaluation.atg_preview import TRACK
from motionlab.experiments.settings import defaults
from motionlab.experiments.tracking import Library
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import backend
from motionlab.tasks.squat import strict_terminal
from motionlab.tasks.tracking import Targets, observe
from motionlab.training.tracking_rollout import rollout

ROOT = os.getenv("MOTIONLAB_TRACKING_LIBRARY")
DONOR = os.getenv("MOTIONLAB_FLEX_ARCHIVE")
WARP = os.getenv("MOTIONLAB_TRACKING_WARP")


@unittest.skipUnless(ROOT and DONOR, "provide the reviewed v2 library and knee donor")
class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        opts = argparse.Namespace(
            **{**defaults["track"], "lanes": 2}, slots=[0, 9], activation_input=True
        )
        cls.lib = Library(Path(ROOT), Path(DONOR), opts)
        cls.policy = cls.lib.fresh(opts).eval()

    def test_reject_wrong_split_and_inverted_markers(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            partition(ROOT, TRACK, "train", slots=[0, 18])
        with self.assertRaisesRegex(ValueError, "marker order"):
            partition(ROOT, TRACK[::-1], "train")

    @torch.no_grad()
    def check_device(self, device):
        lib = self.lib
        m = lib.unique[0]
        world = backend(m, 2, 1, device, subjects=(lib.unique, lib.ids))
        actor = self.policy.to(world.device)
        try:
            meter = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
            # Mid-descent versus the body actually in bilateral soft contact.
            starts = [
                next(s for s in lib.starts if s.phase == j and s.clip == i)
                for i, j in enumerate((1, 3))
            ]
            plan = Targets(world, lib.clips, starts, 2)
            weight = torch.as_tensor(lib.weight, device=world.device, dtype=world.dtype)
            meter.reset(plan.initial, plan.origin, plan.feet)
            body = meter.observe(first=True)
            current = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
            for real, expected in zip(current, plan.at(0), strict=True):
                torch.testing.assert_close(real, expected, rtol=0, atol=1e-5)
            self.assertTrue(torch.equal(body.loads, torch.zeros_like(body.loads)))
            target = plan.tokens(current, body, 0, weight)
            masked = plan.tokens(current, body, 0, weight, False)
            self.assertEqual(float(masked[:, :-1].abs().max()), 0.0)
            torch.testing.assert_close(target[:, -1], masked[:, -1])
            pred = target[:, :8, :3] + plan.origin[:, None]
            torch.testing.assert_close(pred, plan.at(1).points)
            trial = rollout(actor, meter, plan, weight)
            self.assertGreater(float(trial.metrics[0, 1, 2]), 350)
            self.assertLess(float(trial.metrics[0, 0, 2]), 200)
            self.assertEqual(trial.batch.issued.shape[-1], 354)
            self.assertTrue(
                ((trial.batch.issued >= 0) & (trial.batch.issued <= 1)).all()
            )
            x = trial.batch
            torch.testing.assert_close(
                x.replay(actor).mean, x.mean, atol=1e-6, rtol=1e-6
            )
            # Re-initialization cannot carry a previous policy command or loads.
            again = rollout(actor, meter, plan, weight)
            torch.testing.assert_close(x.issued, again.batch.issued, atol=1e-6, rtol=0)
            # Native sampling skips a lane after its first failed tick. Warp can
            # keep it resident. Re-execute all eight physical ticks on both
            # backends without skipping to check even the discarded suffix.
            meter.reset(plan.initial, plan.origin, plan.feet)
            all_ticks = torch.stack(
                [world.step(u.to(world.dtype))[1] for u in x.issued for _ in range(4)]
            )
            return tuple(
                t.detach().cpu().double()
                for t in (
                    x.issued,
                    x.state,
                    trial.metrics,
                    x.reward,
                    x.duration,
                    x.terminal,
                    all_ticks,
                )
            )
        finally:
            world.close()
            self.policy.cpu()

    def test_native(self):
        self.check_device("native")

    @unittest.skipUnless(WARP, "set MOTIONLAB_TRACKING_WARP to cpu or a CUDA device")
    def test_warp(self):
        from motionlab.infra.warp import warp_scope

        native = self.check_device("native")
        with warp_scope(WARP):
            dev = self.check_device(WARP)
        for i in (4, 5):
            torch.testing.assert_close(native[i], dev[i], atol=0, rtol=0)
        active = (torch.arange(4)[None, :, None] < 4 * native[4][:, None]).flatten(0, 1)
        self.assertTrue(active.any() and (~active).any())
        for measurements in (native, dev):
            torch.testing.assert_close(
                measurements[2][active], measurements[6][active], atol=1e-5, rtol=1e-5
            )
        torch.testing.assert_close(strict_terminal(native[6]), strict_terminal(dev[6]))
        for i, atol in ((0, 2e-5), (1, 3e-4), (3, 3e-4)):
            torch.testing.assert_close(native[i], dev[i], atol=atol, rtol=0)
        torch.testing.assert_close(
            native[6][:, :, :10], dev[6][:, :, :10], atol=0.02, rtol=0
        )
        torch.testing.assert_close(
            native[6][:, :, 10:], dev[6][:, :, 10:], atol=0.1, rtol=0
        )

    def test_sampler_and_action_stream_resume(self):
        from motionlab.experiments.tracking import Session, verify_snapshot
        import copy

        opts = argparse.Namespace(
            **{**defaults["track"], "lanes": 2}, adaptive=True, activation_input=True
        )
        first = Session(self.lib, opts, torch.device("cpu"))
        first.mix.observe([0, 2], [0.2, 0.9])
        first.mix.draw(first.rng, 5)
        torch.randn(354, generator=first.white)
        checkpoint = copy.deepcopy(first.record({}))
        verify_snapshot(checkpoint, {}, first, self.lib, torch.device("cpu"))
        second = Session(self.lib, opts, torch.device("cpu"), checkpoint)

        def draw(s):
            return [
                (r.clip, r.step, r.phase) for r in self.lib.sample(s.mix, s.rng, False)
            ]

        self.assertEqual(draw(first), draw(second))
        self.assertTrue(
            torch.equal(
                torch.randn(2, 354, generator=first.white),
                torch.randn(2, 354, generator=second.white),
            )
        )

    @torch.no_grad()
    def test_opening_command_and_muscle_assignment(self):
        """Compare only the first motor interval. Fixed commands are offline probes."""
        opts = argparse.Namespace(
            **defaults["track"], slots=None, activation_input=False
        )
        lib = Library(Path(ROOT), Path(DONOR), opts)
        starts = [s for s in lib.starts if s.phase == 0]
        ids = {id(m): i for i, m in enumerate(lib.unique)}
        subjects = lib.unique, [ids[id(lib.models[s.clip])] for s in starts]
        world = backend(lib.unique[0], len(starts), 1, "native", subjects=subjects)
        self.addCleanup(world.close)
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        plan = Targets(world, lib.clips, starts, 1)
        weight = torch.tensor(
            [-m.opt.gravity[2] * m.body_subtreemass[1] for m in world.models]
        )

        def command(actor):
            x = reader.reset(plan.initial, plan.origin, plan.feet)
            body = reader.observe(first=True)
            current = observe(body, plan.origin, plan.neutral, plan.at(0).peak)
            state = actor.select(x)
            ctx = actor.tracking(
                actor.context(plan.condition, state),
                plan.tokens(current, body, 0, weight),
            )
            return actor.advance(state, ctx)[1].double()

        def count(u):
            reader.reset(plan.initial, plan.origin, plan.feet)
            y = torch.stack([world.step(u)[1] for _ in range(4)])
            return int((~strict_terminal(y).any(0)).sum())

        act = plan.initial[:, -354:]
        self.assertEqual(count(act), len(starts))
        shuffled = act[
            :, torch.randperm(354, generator=torch.Generator().manual_seed(7))
        ]
        self.assertEqual(count(shuffled), 0)
        self.assertEqual(count(act.mean(-1, keepdim=True).expand_as(act)), 0)
        self.assertEqual(count(command(lib.fresh(opts).actor)), 0)
        opts.activation_input = True
        a = lib.fresh(opts).actor
        u = command(a)
        self.assertEqual(count(u), len(starts))
        noise = torch.randn(u.shape, generator=torch.Generator().manual_seed(10))
        self.assertEqual(count((u + opts.sigma * noise).clamp(0, 1)), len(starts))
        a.activation_gain.zero_()
        self.assertEqual(count(command(a)), 0)
