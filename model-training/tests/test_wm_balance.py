import unittest

import mujoco as mj
import numpy as np
from wm_momentum import inferred


class Balance(unittest.TestCase):
    def model(self):
        return mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1" mass="4"/></body></worldbody></mujoco>'
        )

    def test_support_fall_rise(self):
        m = self.model()
        x = np.zeros((4, m.nq + m.nv))
        x[:, 3] = 1
        g = -m.opt.gravity[2] * 0.01
        x[:, m.nq + 2] = [0, 0, -g, 0]
        np.testing.assert_allclose(inferred(m, x), [4 * g, 0, 8 * g], atol=1e-12)

    def test_invalid_base(self):
        m = self.model()
        m.dof_armature[1] = 0.01
        with self.assertRaises(ValueError):
            inferred(m, [])
