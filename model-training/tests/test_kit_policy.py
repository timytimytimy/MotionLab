"""Policy export, periodicity and all-or-nothing physical cycle checks."""

import unittest

import numpy as np
from kit_student import act, score, train


class Policy(unittest.TestCase):
    def test_feedback_and_action_have_separate_harmonics(self):
        size = 80
        q = np.eye(354, 1)
        t = np.arange(size) / size
        x = np.zeros((size, 531))
        x[:, 177:] = 0.4
        k = np.zeros((size, 1, 179))
        k[:, 0, 0] = np.sin(2 * np.pi * t) * 0.1
        k[:, 0, -1] = np.cos(6 * np.pi * t) * 0.05
        teacher = {"Q": q, "K": k, "X": x, "base": x[0, 177:]}
        policy = train(teacher, {"states": np.vstack([x, x[0]])}, n=1, b=3)
        self.assertFalse({"X", "K", "ref"} & policy.keys())
        for phase in [0.25, 0.52, 1.25]:
            state = x[0].copy()
            state[0] = 0.77
            expected = (
                0.4
                + 0.077 * np.sin(2 * np.pi * phase)
                + 0.05 * np.cos(6 * np.pi * phase)
            )
            out = act(policy, state, phase)
            self.assertAlmostEqual(out[0], expected)
            np.testing.assert_allclose(out[1:], 0.4)

    def test_contact_and_controlled_return(self):
        h = np.zeros((200, 7))
        h[:, 2] = np.tile(
            np.r_[np.linspace(0, 125, 20), np.linspace(125, 0, 20), np.zeros(60)], 2
        )
        joints = np.zeros((200, 6))
        joints[:, 1::3] = h[:, 2:3] / 2
        w = np.zeros((200, 5, 3))
        w[:, :, :2] = 300
        r = {
            "period": 100,
            "metrics": h,
            "loads": w,
            "joints": joints,
            "excess_deg": np.zeros(200),
            "coupled_deg": np.zeros(200),
            "coupled_mm": np.zeros(200),
        }

        def passes():
            return [x["passed"] for x in score(r, 120)]

        self.assertEqual(passes(), [True, True])
        w[135, 4, 0] = 0
        self.assertEqual(passes(), [True, False])
        h[87, 2] = 20
        self.assertEqual(passes(), [False, False])
        h[87, 2] = 0
        h[77, 3] = 35
        self.assertEqual(passes(), [False, False])
        h[77, 3] = 0
        joints[19, 4] = 0
        self.assertEqual(passes(), [False, False])
        self.assertFalse(score(r, 160)[0]["passed"])
