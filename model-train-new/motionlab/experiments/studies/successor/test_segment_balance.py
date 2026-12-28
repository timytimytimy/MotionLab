"""Mass attribution is an offline score. Validate it against MuJoCo directly."""

import unittest

import numpy as np

from motionlab.body.physics import mj, model
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies.successor.segment_balance import SegmentBalance
from motionlab.experiments.studies.successor.successor_report import paired_trials


class BalanceTest(unittest.TestCase):
    def test_arm_and_remaining_upper_contributions_add_to_physical_moment(self):
        m = model()
        d = mj.MjData(m)
        stand = m.qpos0.copy()
        calc = SegmentBalance(m, stand)
        q = stand.copy()
        q[0] += 0.19
        q[1] -= 0.03
        q[m.joint("shoulder_elv_l").qposadr] += 0.16
        q[m.joint("hip_flexion_r").qposadr] += 0.21
        original = q.copy()
        result = calc.relative(q)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        hip = d.xpos[calc.hips, :2].mean(0)
        upper = d.subtree_com[calc.upper, :2]
        total = (
            (upper - hip)
            @ calc.axis
            * m.body_subtreemass[calc.upper]
            / m.body_subtreemass[1]
        )
        np.testing.assert_allclose(
            result[:2].sum() + calc.origin[:2].sum(), 1000 * total, atol=1e-9
        )
        self.assertFalse(np.isclose(result[0], 0))
        np.testing.assert_array_equal(q, original)
        translated = stand.copy()
        translated[:2] = q[:2]
        np.testing.assert_allclose(calc.relative(translated), np.zeros(3), atol=1e-9)
        np.testing.assert_array_equal(d.qpos, q)

    def test_offline_reference_supplies_only_two_displacement_signals(self):
        m = model()
        stand = m.qpos0.copy()
        calc = SegmentBalance(m, stand)
        trajectory = np.tile(stand, (3, 1))
        trajectory[1, 2] -= 0.1
        trajectory[1, m.joint("elbow_flex_r").qposadr] += 0.1
        profile = calc.profile(trajectory, np.array([0.0, 0.5, 1.0, 0.5, 0.0]))
        self.assertEqual(profile.shape, (5, 2))
        np.testing.assert_array_equal(profile[0], [0.0, 0.0])
        np.testing.assert_allclose(profile[1], profile[2] / 2)
        np.testing.assert_allclose(profile[:2], profile[:2:-1])

    def test_all_three_prefixes_are_charged_before_multigoal_probes(self):
        cfg = {
            "goal": 130,
            "span": 5,
            "periods": 1,
            "units": 5,
            "schedule": [65, 100],
            "initial_sha256": "a",
            "probe": 0.002,
            "seed": 7,
        }
        prep = 3 * (PERIOD + 115) + 5 * PERIOD
        records = [
            {"horizon": 65, "trials": 98, "steps": prep + 65 * 98},
            {"horizon": 100, "trials": 98, "steps": prep + 165 * 98},
        ]
        key = paired_trials(cfg, records)
        self.assertEqual(key[-1], prep)
        records[-1]["steps"] -= 115
        with self.assertRaisesRegex(ValueError, "budget"):
            paired_trials(cfg, records)
