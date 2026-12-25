import unittest

import mujoco as mj
import numpy as np
from loaded_start import align


def plate():
    m = mj.MjModel.from_xml_string(
        """<mujoco><option cone="elliptic"/><worldbody><geom name="floor" type="plane" size="1 1 .1"/><body pos="0 0 .049"><freejoint/><geom type="box" size=".12 .08 .05" mass="4"/></body></worldbody></mujoco>"""
    )
    return m, mj.MjData(m)


class Init(unittest.TestCase):
    def test_load(self):
        m, d = plate()
        r = align(m, d)
        self.assertLess(r["post_force_N"], 1e-6)
        self.assertLess(r["post_moment_Nm"], 1e-6)
        self.assertEqual(r["inverse_contacts"], 4)
        mj.mj_forward(m, d)
        np.testing.assert_allclose(d.qacc, 0, atol=1e-6)
        np.testing.assert_array_equal(d.qfrc_applied, 0)
        np.testing.assert_array_equal(d.xfrc_applied, 0)

    def test_airborne(self):
        m, d = plate()
        d.qpos[2] = 1.0
        with self.assertRaises(ValueError):
            align(m, d)

    def test_moving(self):
        m, d = plate()
        d.qvel[1] = 0.5
        with self.assertRaises(ValueError):
            align(m, d)
