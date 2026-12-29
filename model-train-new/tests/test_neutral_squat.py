"""Independent demonstration quality and measured source-coordinate checks."""

from pathlib import Path
import shutil
import unittest

import numpy as np

from motionlab.body.high_flexion import fingerprint, source, tracking_body
from motionlab.body.subjects import Shape
from motionlab.data.atg_reference import next_targets
from motionlab.data.demonstration import produce, retime
from motionlab.evaluation.reference_quality import measure
from motionlab.tasks.reference_quality import acceptance, classify, historic_depth

ROOT = Path(__file__).resolve().parents[1]
KNEE = ROOT / "runs/experiments/65/donor/knee.npz"
WEB = ROOT / "runs/web-source"


class Protocol(unittest.TestCase):
    def test_no_loss_of_dwell_or_asymmetric_phases(self):
        values = np.r_[0, 0.5, 1, 1, 1, 0.6, 0]
        guide = dict(f=values, markers=np.tile(values[:, None, None], (1, 4, 3)))
        shifted = retime(guide, (140, 0, 100))
        self.assertEqual(shifted["markers"].shape, (241, 4, 3))
        np.testing.assert_array_equal(np.flatnonzero(shifted["f"] == 1), [140])
        self.assertAlmostEqual(shifted["f"][190], 0.6)
        held = retime(guide, (160, 24, 108))
        np.testing.assert_array_equal(
            np.flatnonzero(held["f"] == 1), np.arange(160, 185)
        )

    def test_depth_classes_do_not_replace_the_fixed_protocol(self):
        r = dict(
            depth_mm=390.0, min_compression_mm=1.0, hip_below_knee_mm=110, knee_deg=136
        )
        self.assertEqual(classify(r), "contact")
        self.assertFalse(historic_depth(r))
        r.update(depth_mm=481)
        self.assertTrue(historic_depth(r))
        r.update(min_compression_mm=-0.2)
        self.assertEqual(classify(r), "below")
        self.assertFalse(historic_depth(r))

    def test_reject_failure_on_one_axis_or_between_decisions(self):
        trace = dict(depth_mm=np.r_[0, 10, 200, 200, 70, 0])
        row = dict(
            bottom_frame=2,
            spine_max_deg=2,
            spine_initial_deg=3,
            planted_frames=6,
            other_support_frames=0,
            self_contact_frames=0,
            foot_mm=0.01,
            foot_deg=0.001,
            margin_deg=0.1,
            max_limit_error=0,
            coupling_error=0,
            horizontal_mm=12,
            support_margin_mm=30,
            min_head_m=0.97,
            return_error=0,
            end_speed=0,
            force_residual_N=1,
            moment_residual_Nm=1,
            joint_residual_Nm=0.1,
            min_estimated_foot_N=20,
        )
        self.assertFalse(acceptance(trace, row))
        for key, bad in [
            ("spine_max_deg", 5.1),
            ("self_contact_frames", 1),
            ("min_estimated_foot_N", 0),
            ("joint_residual_Nm", 2.1),
            ("support_margin_mm", -1),
            ("margin_deg", -0.003),
        ]:
            self.assertTrue(acceptance(trace, {**row, key: bad}), key)


@unittest.skipUnless(
    KNEE.is_file()
    and (WEB / "web-60.npz").is_file()
    and shutil.which("node")
    and (ROOT.parent / "node_modules/three").is_dir(),
    "needs private calibration and Web",
)
class NeutralIntegration(unittest.TestCase):
    def test_real_354_with_compression(self):
        case = dict(
            shape=[0.9, 1.1, 1.1],
            width=441,
            toe=31,
            depth=118,
            shin=40,
            seek_contact=True,
        )
        m = tracking_body(source(KNEE), Shape(*case["shape"]))
        before = fingerprint(m)
        info, path, stand = produce(m, WEB, case)
        trace, row, errors = measure(m, path, stand, case)
        self.assertFalse(errors)
        self.assertEqual(row["achieved"], "contact")
        self.assertLessEqual(trace["lumbar_relative_deg"].max(), 5)
        self.assertGreater(trace["compression_mm"][row["bottom_frame"]].min(), 0)
        self.assertFalse(row["historic_480_485"])
        self.assertEqual(before, fingerprint(m))
        self.assertEqual(len(trace["depth_mm"]), 2301)
        self.assertLess(row["joint_residual_Nm"], 2.0)
        self.assertEqual(path["standing_activation"].shape, (354,))
        self.assertEqual(info["stand_cs"], 60)
        target = next_targets({**trace, **path})
        self.assertEqual(target["points_m"].shape, (115, 8, 3))
        np.testing.assert_allclose(target["dt_s"], 0.04)
        np.testing.assert_allclose(
            path["qpos"][-301:], np.broadcast_to(stand, (301, len(stand))), atol=1e-11
        )
