import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
folder = Path(os.environ.get("MECHANICS_DIR", "."))
ready = (
    all(
        importlib.util.find_spec(k)
        for k in ("mujoco", "opensim", "musclemimic_models", "scipy", "clarabel")
    )
    and (folder / "ch9.osim").exists()
)


@unittest.skipUnless(ready, "CPU donor bundle")
class ReducedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from exact_joints import Exact

        cls.ex = Exact(folder)

    def test_envelopes(self):
        from source_envelope import envelope

        rows = list(envelope(self.ex))
        self.assertEqual(len(rows), 22)
        from source_envelope import install

        first = install(self.ex)
        second = install(self.ex)
        self.assertEqual([r["image"] for r in first], [r["image"] for r in second])
        self.assertGreater(sum(r["old_count"] for r in rows), 1000)
        self.assertLess(max(r["new_peak"] for r in rows), 1e-12)

    def test_wrench(self):
        from grasp_wrench import capacity

        B = np.eye(3)[:, [2, 0, 1]]
        # A single eccentric upward force cannot keep the load level.
        left = np.vstack([B, np.cross([-1, 0, 0], B.T).T])
        right = np.vstack([B, np.cross([1, 0, 0], B.T).T])
        self.assertAlmostEqual(
            capacity([left, right], [10, 4], redistribute=True), 14.0, places=5
        )
        np.testing.assert_allclose(capacity([left], [10]), [10, 10, 0], atol=1e-6)
        np.testing.assert_allclose(
            capacity([left, right], [10, 4]), [14, 14, 8], atol=1e-6
        )

    def test_curvature(self):
        import mujoco as mj
        from wrist_dynamics import Wrist, model

        c = Wrist(self.ex, "l")
        m = model("l", 5, wrist=True, chart=c)
        d = mj.MjData(m)
        c.reset(d)
        c.speed[1:3] = [1.2, -0.8]

        def velocity(t):
            c.q[:] = [0.08, 0.2] + t * c.speed[1:3]
            c.update(d)
            return d.qvel.copy()

        h = 1e-5
        fd = (velocity(h) - velocity(-h)) / (2 * h)
        velocity(0.0)
        np.testing.assert_allclose(fd, c.curvature, atol=1e-7)
        self.assertGreater(max(abs(fd)), 0.01)

    def test_swept_release(self):
        from wrist_dynamics import trial

        r = trial(self.ex, "r", 5, 2, "dual", release=True, swept=True)
        self.assertLess(r["first_unload_ms"], 600)
        self.assertLess(r["plate_depth_mm"], 0.001)
        self.assertLess(r["max_balance_error_N"], 1e-5)
        self.assertAlmostEqual(r["mean_hand_N"], 0.0, places=3)

    @unittest.skipUnless(os.environ.get("MYOSIM_MODELS"), "MyoArm XML")
    def test_hand_lineage(self):
        from wrap_origin import check

        rows = list(check(folder, Path(os.environ["MYOSIM_MODELS"])))
        self.assertEqual(sum(r.get("count", 0) for r in rows), 112)
        self.assertEqual(len({r["name"] for r in rows if r.get("inside")}), 16)
        self.assertEqual(
            len({r["name"] for r in rows if r.get("max_length_change_mm", 0) > 0}), 8
        )

    @unittest.skipUnless(os.environ.get("DN_PROBE"), "source headers")
    def test_reduction(self):
        from reduced_body import probe

        for free in (False, True):
            r = next(probe(folder, os.environ["DN_PROBE"], free))
            self.assertEqual(r["dofs"], 90 if free else 80)
            self.assertGreater(r["lambda_min"], 0)
            for k in ("residual", "power_W", "curvature_error"):
                self.assertLess(r[k], 1e-7)
