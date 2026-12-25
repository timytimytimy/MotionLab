import unittest
import numpy as np
from scipy.optimize import least_squares
from d0_ankle import project, fixture, mj, Rotation


class TestAnkle(unittest.TestCase):
    def setUp(self):
        self.m = fixture().compile()
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)

    def test_native_axes(self):
        m, d = self.m, self.d
        rng = np.random.default_rng(93)
        for side in "lr":
            mj.mj_resetData(m, d)
            mj.mj_forward(m, d)
            ids = [m.joint(k + side).id for k in ("ankle_angle_", "subtalar_angle_")]
            a, b = d.xaxis[ids].copy()

            def foot():
                return d.body("calcn_" + side).xmat.reshape(3, 3).copy()

            base = foot()
            bounds = m.jnt_range[ids]
            poses = rng.uniform(*bounds.T, (50, 2))
            frames = []
            for q in poses:
                d.qpos[m.jnt_qposadr[ids]] = q
                mj.mj_forward(m, d)
                frames.append(foot() @ base.T)
            out = project(np.array(frames), a, b, bounds)
            np.testing.assert_allclose(out[:, :2], poses, atol=1e-10)
            np.testing.assert_allclose(out[:, 5], 0, atol=1e-10)

    def test_bounded_numeric(self):
        m, d = self.m, self.d
        ids = [m.joint(k + "_l").id for k in ("ankle_angle", "subtalar_angle")]
        a, b = d.xaxis[ids]
        bounds = m.jnt_range[ids]
        R = Rotation.from_rotvec(np.random.default_rng(94).normal(size=(32, 3)) * 0.45)
        for actual, row in zip(R, project(R.as_matrix(), a, b, bounds), strict=True):

            def err(q):
                fit = Rotation.from_rotvec(q[0] * a) * Rotation.from_rotvec(q[1] * b)
                return (fit.inv() * actual).as_rotvec()

            sol = least_squares(
                err, [0.0, 0.0], bounds=bounds.T, ftol=1e-13, gtol=1e-13, xtol=1e-13
            )
            self.assertAlmostEqual(row[5], np.linalg.norm(sol.fun), places=7)
            self.assertLessEqual(row[2], row[5] + 1e-10)
