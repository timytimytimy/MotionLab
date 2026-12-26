"""Analytic tests, no private anatomy, weight file, or training dependencies."""

import unittest

import mujoco as mj
import numpy as np
from dip_joint_loads import JointLoads, ground, inverse, memberships, segment_pull, start_state


class Mechanics(unittest.TestCase):
    def test_loaded_hinge_on_old_state(self):
        # Two kilograms, 0.5 m arm, inertia about COM 0.1. Positive angle drops the load.
        m = mj.MjModel.from_xml_string("""
            <mujoco><option gravity="0 0 -10"/>
            <worldbody><body name="lever">
            <joint type="hinge" axis="0 1 0" armature="0.4"/>
            <inertial pos="0.5 0 0" mass="2" diaginertia=".1 .1 .1"/>
            </body></worldbody></mujoco>
        """)
        d, z = mj.MjData(m), mj.MjData(m)
        start_state(m, d, z)
        d.qpos[0] = 1.2
        d.qvel[0] = 2.5
        z.qacc[0] = 3
        # Upward 10 N applied 0.8 m from the hinge.
        z.xfrc_applied[1] = [0, 0, 10, 0, -3, 0]
        net = inverse(m, z, np.array([-8.0]))
        np.testing.assert_allclose(net, [0.6 * 3 - 10 + 8], atol=1e-10)
        np.testing.assert_allclose(z.cfrc_int[1, 3:], [0, 0, 7], atol=1e-10)
        self.assertEqual(z.qpos[0], 0)
        self.assertEqual(z.qvel[0], 0)
        start_state(m, d, z)
        self.assertFalse(np.any(z.xfrc_applied))

    def test_actual_floor_contact(self):
        m = mj.MjModel.from_xml_string("""
            <mujoco><worldbody>
            <geom name="floor" type="plane" size="1 1 .01"/>
            <body name="calcn_r" pos="0 0 .099">
            <freejoint/><geom type="sphere" size=".1" mass="2"/>
            </body></worldbody></mujoco>
        """)
        d, z = mj.MjData(m), mj.MjData(m)
        d.qvel[0] = .02
        mj.mj_forward(m, d)
        start_state(m, d, z)
        z.qacc[:] = d.qacc
        ext, feet = ground(m, d, z)
        np.testing.assert_allclose(ext, d.qfrc_constraint, atol=1e-8)
        np.testing.assert_array_equal(feet[1], np.zeros(3))
        self.assertGreater(feet[0, 2], 0)
        self.assertLess(feet[0, 0], 0)
        np.testing.assert_allclose(inverse(m, z, ext), 0, atol=1e-7)
        np.testing.assert_array_equal(memberships(m, [1]), [[0], [1]])

    def test_cross_cut_and_reversal(self):
        owners = np.array([[0., 0.], [1., 0.], [1., 0.], [1., 1.]])
        xyz = np.array([[0., 0, 0], [3, 4, 0], [3, 4, 0], [3, 4, 2]])
        expected = np.array([[-6., -8., 0], [0, 0, -10]])
        for s in (1, -1):
            np.testing.assert_allclose(segment_pull(owners[::s], xyz[::s], 10), expected)
        with self.assertRaises(ValueError):
            segment_pull(owners[[0, 3]], xyz[1:3], 10)

    def test_window_guard(self):
        probe = JointLoads.__new__(JointLoads)
        probe.window = []
        probe.pull = None
        probe.rows = []
        with self.assertRaises(ValueError):
            probe.finish(20)
        probe.window = [
            dict(net_Nm=np.array([2., 4.]), closure_peak=1e-9),
            dict(net_Nm=np.array([6., 4.]), closure_peak=2e-9),
        ]
        probe.finish(2)
        np.testing.assert_array_equal(probe.rows[0]["net_Nm"], [4., 4.])
        self.assertEqual(probe.rows[0]["closure_peak"], 2e-9)
