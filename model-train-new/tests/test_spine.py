"""Chart equivalence. OpenSim is an optional independent oracle, not a runtime dependency."""

import hashlib
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from motionlab.body.high_flexion import assemble, fingerprint, source, tracking_body
from motionlab.body.physics import coupled_pose, mj
from motionlab.body.spine import BOUNDS, MASTER, SHARES, SOURCE, relative
from motionlab.body.subjects import Shape


ROOT = Path(__file__).resolve().parents[1]
KNEE = Path(
    os.environ.get(
        "MOTIONLAB_FLEX_ARCHIVE", ROOT / "runs/experiments/65/donor/knee.npz"
    )
)
CHART = Path(os.environ.get("MOTIONLAB_SPINE_SOURCE", "ch9.osim"))


@unittest.skipUnless(KNEE.is_file(), "requires the private knee measurements")
class Spine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = source(KNEE)
        cls.m = tracking_body(cls.data)

    def test_native_scaling_and_legacy_isolation(self):
        old = assemble(self.data)
        self.assertNotEqual(fingerprint(old), fingerprint(self.m))
        for m, scale, expected in (
            (old, 1, 1.875),
            (self.m, 0.125, 1),
            (tracking_body(self.data, Shape(0.93, 1.06, 1.1)), 0.125, 1),
        ):
            d = mj.MjData(m)
            coupled_pose(m, d)
            origin = relative(d)
            d.joint(MASTER[0]).qpos[0] = np.radians(-10) * scale
            coupled_pose(m, d)
            angle = Rotation.from_matrix(relative(d) @ origin.T).magnitude()
            self.assertAlmostEqual(np.degrees(angle), 10 * expected, places=8)
            self.assertEqual((m.nu, m.na), (354, 354))
            for key in ("hip_flexion_r", "knee_angle_l", "ankle_angle_r"):
                np.testing.assert_array_equal(m.joint(key).range, old.joint(key).range)
            np.testing.assert_array_equal(
                m.actuator_gainprm[:, 2], old.actuator_gainprm[:, 2]
            )
        for i, name in enumerate(MASTER):
            np.testing.assert_allclose(
                self.m.joint(name).range, BOUNDS[i] * SHARES[0, i]
            )
        self.assertEqual(fingerprint(self.m), fingerprint(tracking_body(self.data)))

    @unittest.skipUnless(
        CHART.is_file(), "set MOTIONLAB_SPINE_SOURCE to the original OpenSim chart"
    )
    def test_sacrum_to_each_segment(self):
        import opensim

        self.assertEqual(hashlib.sha256(CHART.read_bytes()).hexdigest(), SOURCE)
        m = self.m
        d = mj.MjData(m)
        opensim.Logger.setLevelString("error")
        model = opensim.Model(str(CHART.resolve()))
        model.set_assembly_accuracy(1e-12)
        state = model.initSystem()

        def transform(name):
            t = model.getBodySet().get(name).getTransformInGround(state)
            return t.T().to_numpy(), np.array(
                [[t.R().get(i, j) for j in range(3)] for i in range(3)]
            )

        def native(name):
            return d.body(name).xpos, d.body(name).xmat.reshape(3, 3)

        def rel(fn, name):
            p, r = fn("sacrum")
            q, s = fn(name)
            return r.T @ (q - p), r.T @ s

        points = [
            np.eye(3)[k] * x for k in range(3) for x in np.linspace(-0.2, 0.2, 21)
        ]
        points.extend(
            np.random.default_rng(907).uniform(
                [-0.4, -0.14, -0.12], [0.2, 0.14, 0.12], (100, 3)
            )
        )
        for q in points:
            for name, x, scale in zip(MASTER, q, SHARES[0], strict=True):
                coord = model.getCoordinateSet().get(name)
                np.testing.assert_allclose(
                    [coord.getRangeMin(), coord.getRangeMax()],
                    BOUNDS[MASTER.index(name)],
                )
                coord.setValue(state, float(x), False)
                d.joint(name).qpos[0] = scale * x
            model.assemble(state)
            model.realizePosition(state)
            coupled_pose(m, d)
            for level in range(5, 0, -1):
                name = f"lumbar{level}"
                p, r = rel(transform, name)
                y, t = rel(native, name)
                self.assertLess(np.linalg.norm(y - p) * 1000, 1e-6)
                self.assertLess(
                    np.degrees(Rotation.from_matrix(r.T @ t).magnitude()), 1e-6
                )
