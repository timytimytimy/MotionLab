import unittest

import numpy as np
from contact_ports import Ports, cop
from coupling_work import reduce
from plate_reference import fixture
from port_check import drop, mj, offset


class Checks(unittest.TestCase):
    def test_cop(self):
        self.assertIsNone(cop(np.zeros(6), 1))
        self.assertAlmostEqual(offset()["Fz"], 98.1, places=5)
        with self.assertRaises(ValueError):
            cop(np.zeros(6), 0)

    def test_missing(self):
        m, d = fixture(10, 1, True)
        a = Ports(m, {"a": ([2], [0])})
        with self.assertRaises(ValueError):
            a.result(5)
        mj.mj_step(m, d)
        a.observe(d)
        with self.assertRaises(ValueError):
            a.observe(d)
        with self.assertRaises(ValueError):
            Ports(m, {"a": ([2], [0]), "b": ([2], [0])})

    def test_drop(self):
        v = drop(100, 1)
        self.assertLess(v["error_Ns"], 1e-8)
        self.assertGreater(v["worst_window_N"], 100)

    def test_spin(self):
        m = mj.MjModel.from_xml_string("""<mujoco><worldbody><geom type="plane" size="1 1 .1" condim="6"/>
          <body pos="0 0 .049"><freejoint/><geom type="sphere" size=".05" mass="1" condim="6"/></body></worldbody></mujoco>""")
        d = mj.MjData(m)
        d.qvel[5] = 2.0
        a = Ports(m, {"spin": ([1], [0])})
        mj.mj_step(m, d)
        a.observe(d)
        self.assertLess(a.last[0, 5], 0)
        self.assertAlmostEqual(a.last[0, 5], d.qfrc_constraint[5], places=9)

    def test_mass(self):
        M = np.diag([2.0, 3.0, 5.0])
        J = np.array([[-2.0, 0, 1.0]])
        a, f, P = reduce(M, np.array([1.0, 0.0, 0.0]), J, [2], np.array([0.3]))
        np.testing.assert_allclose(J @ a, [-0.3])
        np.testing.assert_allclose(J @ P, 0.0, atol=1e-12)
        np.testing.assert_allclose(M @ a - J.T @ f, [1, 0, 0], atol=1e-10)
