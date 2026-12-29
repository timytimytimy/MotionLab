"""Kinematic review and clock regressions. No policy, learned weights or rollout."""

from pathlib import Path
import shutil
import unittest

import numpy as np

from motionlab.body.high_flexion import assemble, fingerprint, source
from motionlab.body.subjects import standing
from motionlab.data.atg_reference import next_targets, sample, web_guide
from motionlab.evaluation.atg_preview import TRACK, inspect
from motionlab.tasks.atg_preview import check
from motionlab.tasks.squat_progress import BLOCK, PERIOD


ROOT = Path(__file__).resolve().parents[1]
DONOR = ROOT / "runs/experiments/65/donor/knee.npz"
WEB = ROOT / "runs/web-source"


class ReviewProtocol(unittest.TestCase):
    def test_final_target_cannot_wrap_to_a_new_squat(self):
        frames = np.arange(PERIOD * 5 + 1)
        points = np.broadcast_to(frames[:, None, None], (len(frames), 8, 3))
        data = dict(
            time_s=frames * 0.002,
            points_m=points,
            velocity_mps=-points,
            decision_frames=np.r_[frames[: -1 : BLOCK * 5], frames[-1]],
        )
        output = next_targets(data)
        self.assertEqual(output["points_m"].shape, (116, 8, 3))
        np.testing.assert_allclose(output["dt_s"], [0.04] * 115 + [0.01])
        np.testing.assert_array_equal(
            output["points_m"][:, 0, 0], data["decision_frames"][1:]
        )
        self.assertEqual(output["velocity_mps"][-1, 0, 0], -2305)
        data["decision_frames"][-1] = 0
        with self.assertRaises(ValueError):
            next_targets(data)

    def test_reject_trajectory_with_wrong_contact_or_multiple_cycles(self):
        trace = dict(
            depth_mm=np.array([0.0, 200.0, 482.0, 208.0, 0.0]),
            hip_below_knee_mm=np.ones((5, 2)) * 130,
            compression_mm=np.ones((5, 2)) * 2,
        )
        row = dict(
            bottom_frame=2,
            foot_mm=0.0,
            foot_deg=0.0,
            margin_deg=0.1,
            max_limit_error=0.0,
            coupling_error=0.0,
            horizontal_mm=20.0,
            min_head_m=0.72,
            return_error=0.0,
            end_speed=0.0,
            planted_frames=5,
            other_support_frames=0,
        )
        check(trace, row)
        for key, value in [
            ("margin_deg", -0.01),
            ("other_support_frames", 1),
            ("planted_frames", 4),
            ("return_error", 0.1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(trace, {**row, key: value})
        trace["compression_mm"][2, 0] = -1
        with self.assertRaisesRegex(ValueError, "bilateral"):
            check(trace, row)
        trace["compression_mm"][2, 0] = 2
        trace["depth_mm"][4] = 220
        with self.assertRaisesRegex(ValueError, "single cycle"):
            check(trace, row)


@unittest.skipUnless(
    DONOR.is_file()
    and (WEB / "web-60.npz").is_file()
    and (ROOT.parent / "node_modules/three").is_dir()
    and shutil.which("node"),
    "Requires the local donor, stance templates and Web checkout",
)
class MyoFullBodyPreview(unittest.TestCase):
    def test_web_ascent_reaches_same_native_stance(self):
        m = assemble(source(DONOR))
        before = fingerprint(m)
        self.assertEqual(m.nu, 354)
        q = standing(m, WEB, 425, pitch=24)["stand"]
        meta, g = web_guide(m, q, depth=105, shin=34, rise=2.5)
        _, symmetric = web_guide(m, q, depth=105, shin=34, rise=0)
        self.assertGreater(meta["body"]["ankleWidth"], 0.425)
        self.assertEqual(g["markers"].shape, (401, 6, 3))
        np.testing.assert_array_equal(g["markers"][:201], symmetric["markers"][:201])
        self.assertGreater(
            np.max(abs(g["markers"][300] - symmetric["markers"][300])), 0.005
        )
        path = sample(m, q, g, 482.5, PERIOD, BLOCK)
        self.assertNotIn("ctrl", path)
        self.assertNotIn("act", path)
        trace, row = inspect(m, path, q)
        self.assertEqual(row["planted_frames"], 2306)
        self.assertEqual(row["other_support_frames"], 0)
        self.assertAlmostEqual(row["heel_mm"], 425.0, places=2)
        self.assertAlmostEqual(row["toe_deg"], 24.0, places=2)
        self.assertEqual(trace["points_m"].shape, (2306, len(TRACK), 3))
        self.assertGreater(np.linalg.norm(path["qpos"][500] - path["qpos"][1500]), 0.01)
        np.testing.assert_allclose(path["qpos"][-1], q, atol=1e-10)
        self.assertTrue(
            np.all(next_targets({**trace, **path})["velocity_mps"][-1] == 0)
        )
        self.assertEqual(before, fingerprint(m))
