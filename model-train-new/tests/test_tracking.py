import os
import unittest
from pathlib import Path

import numpy as np

from compare_tracking import differences
from data import VALID_DEPTHS
from environment import Batch, PoseReference
from physics import model
from ppo import reset_pool
from reward import tracking_reward


class AngleReward(unittest.TestCase):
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
