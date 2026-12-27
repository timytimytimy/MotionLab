import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from high_knee import (
    ONSET,
    PEAK,
    arc,
    athlete_limits,
    check_model,
    hertz,
    model_id,
    scale,
)
from web_plan import solve


class HighKneeTest(unittest.TestCase):
    @patch.dict(
        "os.environ",
        {
            "MOTIONLAB_KNEE_2023": "example",
            "MOTIONLAB_GLUTE_WRAP": "1",
            "MOTIONLAB_ATHLETE_ROM": "1",
        },
    )
    def test_athlete_version(self):
        self.assertIn("athlete", model_id())
        with self.assertRaises(ValueError):
            check_model({"knee_model": "lai140-glmax2-v1"})

        old = model_id()
        with patch.dict("os.environ", {"MOTIONLAB_ATHLETE_ROM": "lifters"}):
            self.assertIn("lifters", model_id())
            with self.assertRaises(ValueError):
                check_model({"knee_model": old})

    @patch.dict("os.environ", {"MOTIONLAB_ATHLETE_ROM": "1"})
    def test_athlete_limits_keep_wrap(self):
        m = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
        <geom name="IL_at_brim_r_wrap" type="sphere" size=".05"/>
        <site name="a" pos="-.2 0 0"/><site name="b" pos="-.1 0 0"/>
        <site name="side" pos="0 .1 0"/>
        <body><geom size=".02"/>
        <joint name="hip_flexion_r" range="-30 120"/>
        <joint name="ankle_angle_r" axis="1 0 0" range="-40 30"/>
        <joint name="hip_rotation_r" axis="0 1 0" range="-40 40"/>
        <site name="c" pos=".1 .01 0"/><site name="d" pos=".2 .01 0"/>
        </body></worldbody>
        <tendon><spatial name="iliacus_r_tendon"><site site="a"/><site site="b"/>
        <geom geom="IL_at_brim_r_wrap" sidesite="side"/>
        <site site="c"/><site site="d"/></spatial></tendon></mujoco>""")
        athlete_limits(m, "r")
        np.testing.assert_allclose(
            np.rad2deg(m.jnt_range), [[-30, 135], [-40, 33], [-40, 40]]
        )
        with patch.dict("os.environ", {"MOTIONLAB_ATHLETE_ROM": "lifters"}):
            athlete_limits(m, "r")
            np.testing.assert_allclose(
                np.rad2deg(m.jnt_range), [[-30, 135], [-40, 39.2], [-53.6, 46.4]]
            )
        self.assertEqual(m.wrap_prm[2], -1)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.assertGreater(d.ten_length[0], 0.4 + 0.001)
        self.assertEqual(d.ten_wrapnum[0], 6)

    def test_internal_potential(self):
        self.assertEqual(hertz(-0.01, 80), (0, 0))
        x = scale(ONSET) - scale(PEAK)
        self.assertAlmostEqual(hertz(x, 80)[0], 80.0)
        for c in np.linspace(0.0001, x):
            force, _ = hertz(c, 80)
            numerical = (hertz(c + 1e-8, 80)[1] - hertz(c - 1e-8, 80)[1]) / 2e-8
            self.assertAlmostEqual(force, numerical, places=6)

    def test_arc_continuation(self):
        q = np.arange(41) * 0.03
        p = np.column_stack([np.cos(q), np.sin(q)]) * 0.03 + [0.2, -0.3]
        np.testing.assert_allclose(arc(p[:21]), p[21:], atol=1e-10)

    @patch.dict("os.environ", {"MOTIONLAB_KNEE_2023": "example"})
    def test_incompatible_replay(self):
        with self.assertRaises(ValueError):
            check_model({})

    def test_soft_contact_margin(self):
        # A predicted load u-0.8 < 0 contributes a unilateral squared cost.
        a = np.ones((1, 1))
        margin = np.array([[-0.8, 1.0]])
        np.testing.assert_allclose(
            solve(a, np.zeros(1), np.zeros(1), 1, margin), [0.8 / 3], atol=1e-6
        )
        np.testing.assert_allclose(
            solve(a, np.ones(1), np.ones(1), 1, margin), [1], atol=1e-4
        )
