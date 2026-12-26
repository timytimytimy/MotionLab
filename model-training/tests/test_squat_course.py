import unittest

import numpy as np
from squat_course_reward import Curriculum, Progress
from whole_body_course import reference


class CourseTest(unittest.TestCase):
    def test_requires_complete_pair(self):
        c = Curriculum()
        ok = {"certified": True, "standing": True, "success": True}
        c.observe([ok, ok])
        c.observe([ok, dict(ok, certified=False)])
        self.assertEqual(c.streak, 0)
        for _ in range(2):
            c.observe([ok, ok])
        self.assertEqual(c.depth, 0.04)
        c.observe([ok, dict(ok, success=False)])
        self.assertEqual(c.streak, 0)

    def test_progress_no_repeated_reward(self):
        r = Progress()
        info = {
            "valid_transition": True,
            "reason": "running",
            "success": False,
            "terms": {"feet": 0.2, "torso": 0, "balance": 0, "smooth": 0, "effort": 0},
        }
        self.assertGreater(r.reward(info, 0.04, 0.04, 0, True), 0.2)
        self.assertEqual(r.reward(info, 0.04, 0.04, 0, True), 0.2)
        self.assertGreater(r.reward(info, 0.04, 0, 0, True), 0.2)
        self.assertEqual(r.reward(info, 0.04, 0, 0, True), 0.2)
        self.assertEqual(r.reward(dict(info, reason="fall"), 0.04, 0.05, 1, True), -5)
        with self.assertRaises(ValueError):
            r.reward(dict(info, valid_transition=False), 0.04, 0.04, 0, True)

    def test_reference_scaling(self):
        q = np.zeros((3, 9))
        q[:, 3] = 1
        q[1, 7] = 1
        b = q.copy()
        b[1, 8] = 0.5
        ref = reference({"qpos": q, "dt": 0.01}, {"qpos": b, "dt": 0.01}, 0.1605)
        np.testing.assert_allclose(ref["qpos"][1, 7:], [0.5, 0.25])
        self.assertEqual(q[1, 8], 0)
