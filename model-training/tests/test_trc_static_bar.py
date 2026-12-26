import unittest

import numpy as np
from trc_arm_audit import certificate
from trc_loaded_start import plan
from trc_priorities import allocate
from trc_static_bar import balance, cone


class Bar(unittest.TestCase):
    def test_signed_coupling(self):
        M = np.array([[1.0, -1.0], [1.0, -1.0]])
        rhs = np.array([0.4, -0.4])
        self.assertAlmostEqual(certificate(M, rhs)[0], 0.4)
        for k in range(2):
            self.assertAlmostEqual(certificate(M[[k]], rhs[[k]])[0], 0.0)

    def test_polyhedra(self):
        for outer in [True, False]:
            n = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
            F = cone(n, 0.7, outer)
            np.testing.assert_allclose(F @ n, 1.0)
            points = (F + np.roll(F, 1, axis=0)) / 2 if outer else F
            np.testing.assert_allclose(np.linalg.norm(points - n, axis=1), 0.7)

    def test_equal_and_opposite(self):
        J = np.array([[-1.0], [0.0], [0.0], [1.0], [0.0], [0.0], [0.0]])
        M = np.array([[2.0]])
        w = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        x, f, gap = plan(M, np.array([0.0]), J, w)
        self.assertAlmostEqual(gap, 0.0)
        self.assertAlmostEqual(x[0], 0.5)
        self.assertAlmostEqual(f[0], 1.0)
        self.assertIsNone(balance(M, np.zeros(1), J, -w))
        self.assertAlmostEqual(balance(M, np.zeros(1), J, 3 * w)[0], 1.0)

    def test_moment(self):
        J = np.zeros((7, 2))
        J[3] = [1, 1]
        J[5] = [-0.4, 0.4]
        load = np.array([0.0, 0.0, 20.0, 0.0, 0.0, 0.0])
        _, f, _ = plan(np.ones((1, 1)), np.zeros(1), J, load)
        np.testing.assert_allclose(f, [10.0, 10.0])
        self.assertIsNone(balance(np.ones((1, 1)), np.zeros(1), J[:, :1], load))

    def test_arm_distal_conflict(self):
        M = np.zeros((64, 1))
        M[[0, 24]] = 1.0
        rhs = np.zeros(64)
        rhs[0] = 1.0
        x, e, _ = allocate(M, rhs, None, "proximal")
        self.assertAlmostEqual(x[0], 0.5)
        self.assertAlmostEqual(e, 0.5)
        x, e, _ = allocate(M, rhs, None, "distal")
        self.assertAlmostEqual(x[0], 0.0)
        self.assertAlmostEqual(e, 1.0)

    def test_capacity(self):
        from trc_bar_capacity import capacity

        J = np.array([[-1.0], [0.0], [0.0], [1.0], [0.0], [0.0], [0.0]])
        self.assertAlmostEqual(
            capacity(
                np.array([[2.0]]),
                np.array([0.0]),
                J,
                np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            ),
            2.0,
        )

    def test_points(self):
        import mujoco as mj
        from trc_points import point

        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="capsule" size=".01 .08" pos=".0245 0 0"/><geom type="ellipsoid" size=".03 .02 .01" pos=".0445 0 0"/></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        for g in range(2):
            p, n = point(m, d, g, np.zeros(3), np.eye(3))
            np.testing.assert_allclose(p, [0.0145, 0.0, 0.0], atol=1e-10)
            np.testing.assert_allclose(n, [-1.0, 0.0, 0.0], atol=1e-10)

    def test_effort(self):
        from trc_effort import effort

        J = np.array([[-1.0], [0.0], [0.0], [1.0], [0.0], [0.0], [0.0]])
        x, f, check = effort(
            np.ones((1, 2)), np.zeros(1), J, np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        )
        np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-6)
        np.testing.assert_allclose(f, [1.0], atol=1e-6)
        self.assertLess(check, 1e-6)

    def test_body_and_bar(self):
        from trc_whole_load import whole

        M = np.zeros((7, 1))
        M[-1] = 1.0
        J = np.zeros((13, 1))
        J[[2, 6, 9], 0] = [-1, -1, 1]
        G = np.zeros((7, 1))
        G[2] = 1.0
        load = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        val, w, check = whole(M, np.zeros(7), J, G, load)
        self.assertAlmostEqual(val, 1.0)
        self.assertLess(check, 1e-6)
        G[-1] = 0.5
        val, w, check = whole(M, np.zeros(7), J, G, load)
        self.assertAlmostEqual(val, 0.0)


class ShoulderReset(unittest.TestCase):
    def test_equilibrium_after_nonzero_slider_speed(self):
        import os
        from pathlib import Path
        from shoulder_motor import Bank

        bank = Bank(Path(os.environ["TSM_DIR"]), ["TrapeziusScapula_M"])
        source, _, joint = bank.parts[0]
        length = [source.getLength(bank.orig)]
        expected = bank.forces(length, 0.4)
        for v in (0.25, -0.25):
            joint.updCoordinate().setSpeedValue(bank.state, v)
            actual = bank.forces(length, 0.4)
            self.assertEqual(joint.getCoordinate().getSpeedValue(bank.state), 0.0)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
