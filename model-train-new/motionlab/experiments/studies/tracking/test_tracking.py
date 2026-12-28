import os
import unittest
from pathlib import Path

import numpy as np

from motionlab.body.physics import model
from motionlab.data.web import VALID_DEPTHS
from motionlab.experiments.studies._shared.environment import Batch, PoseReference
from motionlab.experiments.studies._shared.reward import (
    DirectionReward,
    direction_only_reward,
    joint_similarity,
    tracking_reward,
)
from motionlab.experiments.studies._shared.tracking import differences, movement_metrics
from motionlab.experiments.studies.tracking.ppo import reset_pool


class AngleReward(unittest.TestCase):
    def test_sign_only_uses_joint_and_instant(self):
        # Identical direction, unequal magnitude and absolute position.
        q = np.array([[8.0, 12.0], [-2.0, 1.0], [1.0, 2.0], [8.0, 12.0]])
        ref = np.zeros_like(q)
        dt = np.array([[1.0, -1.0]] * 4)
        move = np.array([[1.0, -1.0], [5.0, -5.0], [-1.0, 1.0], [0.0, -3.0]])
        valid = np.ones(4, dtype=bool)
        score = direction_only_reward(q, q + move, ref, dt, valid)
        np.testing.assert_allclose(score, [0.02, 0.02, 0.0, 0.01])
        np.testing.assert_array_equal(
            direction_only_reward(q, q + move, ref, ref, valid), 0
        )
        np.testing.assert_array_equal(
            direction_only_reward(q, q + move, ref, dt, ~valid), 0
        )

    def test_reversal_and_repeated_excursion(self):
        d = DirectionReward(1, 1)
        x = lambda v: np.deg2rad(np.array([[v]]))

        def credit(a, b, r, t):
            return d.step(x(a), x(b), x(r), x(t), np.array([True]))[0]

        self.assertAlmostEqual(credit(0, 1, 0, 1), 0.02)
        self.assertEqual(credit(1, 0, 1, 2), 0.0)
        self.assertEqual(credit(0, 1, 2, 3), 0.0)
        self.assertGreater(credit(1, 0, 3, 2), 0.0)
        d.reset(0)
        self.assertAlmostEqual(credit(2, 1, 2, 1), 0.02)

    def test_broad_reward_is_sensitive_far_from_target(self):
        err = np.deg2rad(np.array([33, 30, 10, 0]))
        original = joint_similarity(err)
        wide = joint_similarity(err, broad=True)
        self.assertGreater(wide[1] - wide[0], original[1] - original[0])
        self.assertTrue((np.diff(wide) > 0).all())
        self.assertAlmostEqual(wide[-1], 1.0)

    def test_small_moves_score_but_are_identified_separately(self):
        q = np.tile(np.linspace(0, 1, 51)[:, None], (1, 10))
        metrics = movement_metrics(q * 0.01, q, 50)
        self.assertEqual(metrics["hit10"], 1)
        self.assertEqual(metrics["hit50"], 1)
        self.assertEqual(metrics["useful50"], 0)
        self.assertIsNone(movement_metrics(q, q, 49)["hit10"])

    def test_each_joint_improves_independently(self):
        target = np.full((4, 10), 0.3)
        stand = np.zeros(10)
        for joint in range(10):
            pose = target.copy()
            pose[:, joint] += np.deg2rad([0, 5, 10, 20])
            scores = tracking_reward(pose, target, stand, True)
            self.assertTrue(np.all(np.diff(scores) < 0))
        np.testing.assert_array_equal(tracking_reward(stand, target, stand, True), 0)
        np.testing.assert_array_equal(tracking_reward(target, target, stand, False), 0)

    def test_compare_excludes_reset_and_unpaired_tail(self):
        q = np.deg2rad(np.full((5, 10), 7.0))
        q[[0, 4], :] = 999
        values = differences(q, np.zeros_like(q), 3)
        self.assertAlmostEqual(values["mean_deg"], 7)
        self.assertIsNone(values["first_500ms_deg"])

    def test_reference_lookup_and_physics(self):
        data = Path(os.environ.get("MOTIONLAB_DATA", "runs/verified/web.npz"))
        if not data.is_file():
            self.skipTest("Web library unavailable")
        web = dict(np.load(data))
        if "reset_ref" not in web:
            self.skipTest("Rebuild Web library for angle tracking")
        m = model()
        ref = PoseReference(m, web)
        rows = np.arange(len(ref.index))
        clip, start = ref.index.T
        self.assertFalse(np.isin(ref.clips[:, 0], VALID_DEPTHS).any())
        last = ref.clips[clip, 2] - 1 - start
        for age in (np.zeros_like(rows), np.ones_like(rows), last):
            target, active = ref.at(rows, age)
            self.assertTrue(active.all())
            np.testing.assert_array_equal(target, ref.angles[clip, start + age])
        self.assertFalse(ref.at(rows, last + 1)[1].any())
        broken = web | {"reset_ref": np.roll(web["reset_ref"], 1, axis=0)}
        with self.assertRaises(ValueError):
            PoseReference(m, broken)

        selected = reset_pool(web, 210)
        filtered = PoseReference(m, selected)
        np.testing.assert_array_equal(filtered.clips[filtered.index[:, 0], 1], 210)
        self.assertEqual(len(selected["reset"]), 25)
        with self.assertRaises(ValueError):
            reset_pool(web, 123)
        base = Batch(m, web, 17)
        trial = Batch(m, web, 17, tracking=True)
        for i in range(42):
            np.testing.assert_array_equal(base.obs(), trial.obs())
            u = base.current["act"]
            goal, active = ref.at(trial.rows, trial.age + 1)
            b, bd, ba, *_ = base.step(u)
            t, td, ta, *_ = trial.step(u)
            np.testing.assert_array_equal(bd, td)
            np.testing.assert_array_equal(ba, ta)
            for key in b:
                np.testing.assert_array_equal(b[key], t[key])
            valid = ~td
            expected = tracking_reward(
                trial.current["q"][:, ref.ids], goal, ref.stand, active
            )
            np.testing.assert_allclose(t["tracking"][valid], expected[valid])
            np.testing.assert_array_equal(t["tracking"][td], 0)
        self.assertGreater(trial.count.sum(), len(trial.ds))
