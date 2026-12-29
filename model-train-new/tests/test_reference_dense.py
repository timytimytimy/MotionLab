"""Dense reference acceptance without a learning policy or new demonstration."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from motionlab.body.high_flexion import fingerprint, source, tracking_body
from motionlab.body.spine import MASTER
from motionlab.body.subjects import Shape
from motionlab.data.clip_store import catalogue, load_record
from motionlab.evaluation import reference_quality as quality


def pose(*args, **kwargs):
    depth = 30 - abs(np.arange(61) - 30)
    return dict(depth_mm=depth), dict(
        bottom_frame=30,
        depth_mm=30,
        spine_max_deg=3,
        spine_initial_deg=4,
        planted_frames=61,
        other_support_frames=0,
        self_contact_frames=0,
        foot_mm=0,
        foot_deg=0,
        margin_deg=1,
        max_limit_error=0,
        coupling_error=0,
        horizontal_mm=0,
        support_margin_mm=40,
        min_head_m=1,
        return_error=0,
        end_speed=0,
        heel_mm=420,
        hip_below_knee_mm=30,
        min_compression_mm=-4,
        knee_deg=117,
    )


class DenseScreen(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            opt=SimpleNamespace(timestep=0.002),
            joint=lambda i: SimpleNamespace(name=MASTER[i]),
        )
        self.case = dict(width=420, toe=24)
        self.path = dict(
            qpos=np.arange(61, dtype=float)[:, None],
            qvel=np.zeros((61, 1)),
            web_phase=np.r_[np.zeros(4), np.ones(3), np.zeros(6)],
            decision_frames=np.arange(0, 61, 20),
        )
        self.calls = []
        self.events = {}

        def solve(m, q, v, a, *, coordinate_scale):
            t = int(q[0])
            self.calls.append((t, float(v[0]), float(a[0])))
            return dict(
                dict(root_force_N=0, root_moment_Nm=0, joint_Nm=0, foot_N=[300, 302]),
                **self.events.get(t, {}),
            )

        for name, replacement in (
            ("inspect", pose),
            ("independent", lambda m: range(3)),
            ("toe_axis", lambda m, stand: [24, 24]),
            ("feasibility", solve),
        ):
            scope = patch.object(quality, name, replacement)
            scope.start()
            self.addCleanup(scope.stop)

    def measure(self, **kwargs):
        return quality.measure(
            self.model, self.path, self.path["qpos"][0], self.case, **kwargs
        )

    def test_off_grid_failure_and_complete_trace(self):
        self.events = {
            6: dict(root_force_N=2.01),
            7: dict(root_moment_Nm=2.02, root_force_N=2.01),
            8: dict(joint_Nm=3),
            12: dict(foot_N=[0, 650]),
            14: dict(root_force_N=2, root_moment_Nm=2, joint_Nm=2),
        }
        coarse, old, reasons = self.measure()
        self.assertFalse(reasons)
        self.assertNotIn("inverse_complete", old)
        self.calls.clear()
        trace, row, reasons = self.measure(dense=True)
        self.assertEqual(
            reasons, ["root force", "root moment", "joint moment", "both feet loaded"]
        )
        self.assertEqual(row["inverse_bad_ranges"], [[6, 8], [12, 12]])
        self.assertEqual(row["inverse_bad_ticks"], 4)
        self.assertEqual(row["coarse_inverse_samples"], old["inverse_samples"])
        self.assertTrue(row["inverse_complete"])
        self.assertEqual(row["inverse_solves"], 61)
        self.assertEqual(len(self.calls), 61)
        self.assertEqual(row["moment_peak_tick"], 7)
        self.assertEqual(row["foot_min_tick"], 12)
        np.testing.assert_array_equal(trace["inverse_ticks"], np.arange(61))
        for name in ("inverse_foot_N", "inverse_residuals"):
            np.testing.assert_array_equal(
                trace[name][coarse["inverse_ticks"]], coarse[name]
            )

    def test_reject_before_inverse_if_actual_grade_differs_in_either_direction(self):
        for grade in ("contact", "parallel"):
            self.case.update(
                measured_grade=grade, target_grade="contact", fallback=True
            )
            _, row, reasons = self.measure(dense=True)
            self.assertEqual(row["achieved"], "below")
            self.assertFalse(row["target_met"])
            self.assertEqual(reasons, ["different measured grade"])
        self.assertFalse(self.calls)
        self.case.update(measured_grade="below", fallback=False)
        self.assertEqual(self.measure(dense=True)[2], ["insufficient squat depth"])
        self.assertFalse(self.calls)

    def test_coarse_rejection_skips_all_missing_ticks(self):
        self.events = {20: dict(root_force_N=3)}
        _, row, reasons = self.measure(dense=True)
        self.assertEqual(reasons, ["root force"])
        self.assertFalse(row["inverse_complete"])
        self.assertEqual(row["inverse_bad_ranges"], [[20, 20]])
        self.assertEqual(row["inverse_samples"], len(self.calls))
        self.assertLess(len(self.calls), 61)

    def test_exact_reuse_includes_velocity_and_acceleration_and_is_local(self):
        self.case.update(measured_grade="below")
        self.path["qpos"][:] = 0
        self.path["qvel"][6] = 1
        _, row, reasons = self.measure(dense=True)
        self.assertFalse(reasons)
        self.assertEqual(row["inverse_samples"], 61)
        self.assertEqual(row["inverse_solves"], 4)
        self.assertCountEqual(
            self.calls, [(0, 0, 0), (0, 1, 0), (0, 0, 250), (0, 0, -250)]
        )
        self.events = {0: dict(root_moment_Nm=2.01)}
        self.assertEqual(self.measure(dense=True)[2], ["root moment"])

    def test_hidden_nonfinite_is_not_accepted(self):
        self.events = {8: dict(root_moment_Nm=np.nan)}
        with self.assertRaisesRegex(ValueError, "Nonfinite inverse dynamics"):
            self.measure(dense=True)


@unittest.skipUnless(
    os.getenv("MOTIONLAB_REFERENCE_V2") == "1", "requires original v2 library and donor"
)
class ExistingLibrary(unittest.TestCase):
    def test_old_slot_28_retains_archive_but_fails_new_screen(self):
        root = Path(__file__).resolve().parents[1] / "runs"
        folder = root / "teacher-library-v2"
        record = next(
            r for r in catalogue(folder) if r["file"] == "trial-0000028-000.npz"
        )
        case = record["case"]
        m = tracking_body(
            source(root / "experiments/65/donor/knee.npz"), Shape(*case["shape"])
        )
        before = fingerprint(m)
        path = load_record(folder, record)
        trace, row, reasons = quality.measure(
            m, path, path["qpos"][0], case, dense=True
        )
        self.assertEqual(before, fingerprint(m))
        self.assertEqual(reasons, ["root force", "root moment"])
        self.assertEqual(row["inverse_bad_ranges"], [[1802, 1815]])
        self.assertEqual(row["inverse_bad_ticks"], 14)
        self.assertEqual(row["coarse_inverse_samples"], len(path["inverse_ticks"]))
        self.assertEqual(row["inverse_samples"], len(path["qpos"]))
        self.assertEqual(row["force_peak_tick"], 1806)
        self.assertEqual(row["moment_peak_tick"], 1806)
        self.assertAlmostEqual(row["force_residual_N"], 2.338449, places=5)
        self.assertAlmostEqual(row["moment_residual_Nm"], 2.726118, places=5)
        self.assertLess(row["inverse_solves"], row["inverse_samples"])
        for k in ("inverse_residuals", "inverse_foot_N"):
            np.testing.assert_allclose(
                trace[k][path["inverse_ticks"]], path[k], atol=1e-8, rtol=1e-8
            )
        load_record(folder, record)
