"""Training references never stand in for physical state snapshots."""

import unittest

import numpy as np
from web_policy import combine
from web_reference import clock, profile


class WebReferenceTest(unittest.TestCase):
    def test_full_timing(self):
        s = clock({"down": 100, "hold": 12, "up": 97})
        self.assertEqual(len(s), 210)
        self.assertEqual((s[0], s[-1]), (0, 0))
        self.assertTrue((np.diff(s[:101]) > 0).all())
        self.assertTrue((s[100:113] == 1).all())
        self.assertTrue((np.diff(s[112:]) < 0).all())

    def test_no_depth_extrapolation(self):
        with self.assertRaisesRegex(ValueError, "incomplete descent"):
            profile({"frames": [{"height": 0.94}, {"height": 0.88}]})

    def test_reject_controls_and_load(self):
        entry = {
            "provenance": np.array("synthetic-web-ik"),
            "bar_kg": np.array(0),
            "goal_mm": np.array(40),
            "reset_allowed": np.array(False),
            "dt": np.array(0.01),
        }
        for key, value in (
            ("reset_allowed", True),
            ("bar_kg", 100),
            ("goal_mm", 321),
            ("dt", 0.02),
        ):
            with self.assertRaisesRegex(ValueError, "validated"):
                combine(None, {**entry, key: np.array(value)}, None)


class GuidanceTest(unittest.TestCase):
    def teacher(self):
        from types import SimpleNamespace

        import torch

        norm = SimpleNamespace(mean=torch.arange(277, dtype=torch.float32))
        return SimpleNamespace(
            goals=torch.ones(236, 277),
            initial=torch.ones(1, 3124),
            model=SimpleNamespace(pi=SimpleNamespace(goal_norm=norm)),
            motion=object(),
        )

    def test_no_reference_clears_both_goals_and_reward(self):
        import torch
        from web_guidance import no_reference

        t = self.teacher()
        blank = no_reference(t)
        self.assertIsNone(blank.motion)
        self.assertEqual(blank.goals.shape, (1, 277))
        torch.testing.assert_close(blank.goals[0], t.model.pi.goal_norm.mean)
        torch.testing.assert_close(blank.initial[:, 2141:2418], blank.goals)
        torch.testing.assert_close(blank.initial[:, :2141], t.initial[:, :2141])
        torch.testing.assert_close(blank.initial[:, 2418:], t.initial[:, 2418:])
        self.assertTrue(torch.all(t.initial == 1))

    def test_alternate_by_reset_and_fade_at_episode_boundary(self):
        from web_guidance import Guidance

        g = Guidance(self.teacher(), None, None, 7, True)
        g.ids = ["a", "b"]
        g.web = {"a": object(), "b": object()}
        self.assertEqual(
            [g.select(x, 0.1)[0] for x in [30, 50, 30, 50]],
            ["a", "human", "human", "b"],
        )
        self.assertEqual(g.select(65, 0.75)[0], "none")
        self.assertEqual(g.select(0, 1)[0], "none")

    def test_reset_phase_uses_clip_duration(self):
        from types import SimpleNamespace

        from web_guidance import Guidance

        g = Guidance(self.teacher(), None, None, 7, False)
        g.ids = ["a"]
        g.web = {"a": SimpleNamespace(goals=[None] * 221)}
        notes = []

        def fake(*args):
            return SimpleNamespace(phase=75)

        live = g.begin(fake, {}, 30, None, 0, lambda **kw: notes.append(kw))
        self.assertEqual(live.phase, 70)
        self.assertEqual(notes[0]["reference"], "a")


class WebLumbarTest(unittest.TestCase):
    def test_follow_active_joint_links_and_intersect_ranges(self):
        import mujoco as mj
        from web_reference import WebScreen

        names = ["L4_L5_FE", "Abs_r3", "L2_L3_FE", "L1_L2_FE", "L3_L4_FE"]
        ratios = [1, 5, 1, 2, 1]
        joints = "".join(
            f'<joint name="{name}" range="-1 1"/>'
            for name in ["flex_extension", *names]
        )
        links = "".join(
            f'<joint joint1="{name}" joint2="flex_extension" polycoef="0 {ratio} 0 0 0"/>'
            for name, ratio in zip(names, ratios, strict=True)
        )
        model = mj.MjModel.from_xml_string(
            f'<mujoco><compiler angle="radian"/><worldbody><body><freejoint/><geom size=".1"/><body>{joints}<geom size=".1"/></body></body></worldbody><equality>{links}</equality></mujoco>'
        )
        s = WebScreen.__new__(WebScreen)
        s.m, s.q0 = model, model.qpos0.copy()
        s.curves, s.legs, s.pos, s.vel = [], [], [], []
        s.enable_trunk()
        np.testing.assert_allclose(s.bounds(), [[-0.2, 0.2]])
        self.assertEqual(s.spine_gain, 6)
        x = np.r_[np.zeros(6), -0.15]
        np.testing.assert_allclose(s.pose(x)[8:], np.array(ratios) * x[-1])
        np.testing.assert_allclose(model.joint("flex_extension").range, [-1, 1])
