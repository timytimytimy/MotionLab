import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from trc_control import Drive
from trc_reduced import Knee


class Reduced(unittest.TestCase):
    def test_commands(self):
        drive = Drive()
        for u in [
            np.zeros(416),
            np.zeros(438),
            np.full(428, np.nan),
            np.full(428, -1.0),
            np.full(428, 1.01),
        ]:
            with self.assertRaises(ValueError):
                drive.accept(u)
        u = np.ones(428)
        drive.accept(u)
        u[:] = 0
        self.assertTrue(np.all(drive.command == 1))

    def test_curvature(self):
        class Square:
            def calcValue(self, u):
                return u.get(0) ** 2

            def calcDerivative(self, ids, u):
                return 2 * u.get(0) if len(ids) == 1 else 2

        k = Knee.__new__(Knee)
        k.curves = [(1, 1, 0, 0, Square())]
        k.P = np.array([[1.0], [0.0]])
        k.ids = {0: 0}
        d = SimpleNamespace(qpos=np.array([0.5, 0.25]), qvel=np.array([3.0, 3.0]))
        np.testing.assert_array_equal(k.chart(d), [0, 18])
        d.qvel[1] = 0
        with self.assertRaises(ValueError):
            k.chart(d)

    def test_native(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 .1"/><body pos="0 0 .099"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        d.qvel[0] = 0.05
        k = Knee(SimpleNamespace(m=m, ex=SimpleNamespace(curves={})), "none")
        mj.mj_step1(m, d)
        k.step(m, d)
        ref = mj.MjData(m)
        ref.qvel[0] = 0.05
        mj.mj_step(m, ref)
        np.testing.assert_allclose(d.qvel, ref.qvel, atol=1e-8, rtol=0)
