"""Check paired changes and the separation of first failure, suffix and task success."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .credit import CHANGES, options
from .credit_diagnostics import reversals
from .credit_report import (
    check_settings,
    count,
    failed_standing,
    first_ranking,
    knee_checks,
)
from .paired import dense_options
from .run import INPUTS, REFERENCES


class Pairing(unittest.TestCase):
    def test_resolved_configuration_allows_only_prescribed_changes(self):
        baseline = dict(donor="same", options=dict(seed=7, lr=5e-5, gamma=0.99))
        check_settings("base", baseline, baseline)
        variant = dict(
            baseline,
            options=dict(
                baseline["options"],
                training_stop="prefix",
                training_score="progress",
                reset_activation="recruit",
                expert_shared=0.5,
                expert_rms=0.2,
                expert_kl=0.03,
                mirror_weight=0.1,
            ),
        )
        check_settings("without-gamma", variant, baseline)
        for bad in (
            dict(variant, donor="other"),
            dict(variant, options=dict(variant["options"], lr=0.01)),
        ):
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                check_settings("without-gamma", bad, baseline)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            check_settings("combined", variant, baseline)

    def test_knee_at_40_is_distinct_from_first_crossing_and_later_recovery(self):
        early = dict(
            knee_first_ms="18",
            first_limit_ms="18",
            knees_back_ms="",
            knee40_min_deg="-4.5",
            recovery40="False",
            mean_actuator10_nm="-8",
        )
        late = dict(early, knee_first_ms="42", knee40_min_deg="2", knees_back_ms="60")
        other = dict(
            early, first_limit_ms="12", knees_back_ms="38", knee40_min_deg=".3"
        )
        report = knee_checks([early, late, other])
        self.assertEqual(report["knee_by_40"], 2)
        self.assertEqual(report["knee_at_first_limit"], 1)
        self.assertEqual(report["both_back_by_80"], 1)
        self.assertEqual(report["over_at_40"], 1)
        self.assertEqual(report["extension_max_deg"], 4.5)
        self.assertEqual(report["extension_min_deg"], 0)

    @unittest.skipUnless(
        all(Path(p).is_file() for p in INPUTS), "Private ten-clip pilot required"
    )
    def test_native_onset_changes_only_the_reward(self):
        import argparse
        import torch
        from motionlab.experiments.tracking import Library, Session, arguments, settings
        from motionlab.infra.storage import digest
        from motionlab.tasks.tracking_rules import TrackingRules
        from motionlab.training.tracking_rollout import rollout
        from .entry import JointTrace, inputs

        if any(digest(Path(p)) != stamp for p, stamp in INPUTS.items()):
            self.skipTest("Different demonstration library")
        parser = argparse.ArgumentParser()
        arguments(parser)
        args = settings(
            parser.parse_args([REFERENCES, "unused", *options("onset", 7, 20)])
        )
        args.candidates = 1
        args.threads = 1
        lib = Library(
            Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), args
        )
        session = Session(lib, args, "cpu")
        changed = 0
        for slot, (m, ref) in enumerate(zip(lib.models, lib.clips, strict=True)):
            world = JointTrace(m, 4)
            try:
                reader, plan = inputs(world, ref, [ref.standing] * 4, 1)

                def sample(onset):
                    ep = rollout(
                        session.policy,
                        reader,
                        plan,
                        torch.full(
                            (4,),
                            float(-m.opt.gravity[2] * m.body_subtreemass[1]),
                            dtype=world.dtype,
                        ),
                        rng=torch.Generator().manual_seed(101 + slot),
                        latent_rng=torch.Generator().manual_seed(201 + slot),
                        lattice=session.lattice,
                        rules=TrackingRules(
                            prefix_stop=True, progress=True, onset=onset
                        ),
                    )
                    return ep.batch, world.history()

                a, h = sample(False)
                b, k = sample(True)
                for name in ("issued", "duration", "terminal", "state"):
                    torch.testing.assert_close(
                        getattr(a, name), getattr(b, name), atol=0, rtol=0
                    )
                for name in ("margins", "knees", "torque", "scores"):
                    np.testing.assert_array_equal(getattr(h, name), getattr(k, name))
                changed += int((a.reward != b.reward).sum())
                for i in range(4):
                    trace = k.margins[:, i, :].flatten().numpy()
                    j = int(np.flatnonzero(trace < 0)[0])
                    expected = (
                        -0.05 - 0.75 * (1 - j / 20) - 0.2 * (-trace[j]) / (1 - trace[j])
                    )
                    self.assertAlmostEqual(float(b.reward[0, i]), expected, places=6)
            finally:
                world.close()
        self.assertGreater(changed, 0)

    def test_only_the_named_choice_is_removed(self):
        base, full = options("base", 7, 20), options("full", 7, 20)
        self.assertEqual(base, dense_options())
        for name, (k, v) in CHANGES.items():
            self.assertEqual(full[full.index(k) + 1], v)
            expected = full.copy()
            i = full.index(k)
            if k in base:
                expected[i + 1] = base[base.index(k) + 1]
            else:
                del expected[i : i + 2]
            self.assertEqual(options("without-" + name, 7, 20), expected)
        self.assertEqual(options("fixed", 7, 20), full + ["--fixed-exploration-basis"])
        self.assertEqual(options("onset", 7, 20), full + ["--onset-severity"])
        full[full.index("--training-score") + 1] = "continuous"
        self.assertEqual(options("continuous", 7, 20), full)
        self.assertEqual(
            options("combined", 7, 20),
            full + ["--fixed-exploration-basis", "--onset-severity"],
        )

    def test_distinct_snapshots_and_poses_are_never_compared(self):
        a = dict(
            step=1,
            slot=1,
            frame=3,
            decisions="2",
            strict_ticks="4",
            first_strict_ms="50",
            first_score="0.1",
            first_gae="-0.6",
        )
        b = dict(
            a,
            strict_ticks="3",
            first_strict_ms="40",
            first_score="-0.2",
            first_gae="-0.2",
        )
        result = first_ranking(
            [a, b, dict(a, step=2), dict(b, frame=4), dict(a, slot=2)]
        )
        self.assertEqual(
            (result["pairs"], result["higher_score"], result["higher_gae"]), (1, 1, 0)
        )
        self.assertEqual(result["boundary_pairs"], 1)
        self.assertEqual(
            count([a, b]),
            dict(decisions=4, strict_whole=1, first_breach=2, after_breach=1),
        )

    def test_reverse_goal_requires_matching_reference_phase_and_com(self):
        clip = SimpleNamespace(
            com=np.array([[0.0, 0.0, h] for h in [0.1, 0.2, 0.204, 0.21, 0.1]])
        )
        starts = [
            SimpleNamespace(clip=c, step=s, phase=p)
            for c, s, p in [
                (0, 0, 0),
                (0, 1, 1),
                (0, 2, 4),
                (0, 3, 4),
                (1, 1, 1),
                (0, 1, 2),
            ]
        ]
        self.assertEqual(
            list(reversals(starts, [clip, clip])),
            [None, starts[2], starts[1], None, None, None],
        )

    def test_standing_order_uses_only_equal_duration_attempts_at_same_reset(self):
        early = dict(
            step=1,
            slot=3,
            frame="0",
            ticks="4",
            strict_first_limit="True",
            strict_ticks="1",
            first_score="-.4",
            first_gae=".3",
            min_margin_deg="-5.2",
        )
        late = dict(
            early,
            strict_ticks="2",
            first_score="-.5",
            first_gae=".2",
            min_margin_deg="-4",
        )
        report = failed_standing(
            [
                early,
                late,
                dict(late, step=2),
                dict(early, ticks="8"),
                dict(late, frame="1"),
                dict(late, slot=4),
            ]
        )
        self.assertEqual(report["failed_pairs"], 1)
        self.assertEqual(report["later_milder_pairs"], 1)
        self.assertEqual(report["later_milder_higher_gae"], 0)
