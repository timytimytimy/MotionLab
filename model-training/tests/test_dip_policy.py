import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from dip_policy import Dip, initial, progress, score
from stand_regulate import Controller


class TestDipPolicy(unittest.TestCase):
    def test_progress_is_not_a_survival_reward(self):
        self.assertEqual(progress(0, False, 0, 0.04), 0)
        self.assertEqual(progress(0.08, False, 0, 0.04), 1)
        self.assertEqual(progress(0.04, True, 0, 0.04), 2)
        self.assertEqual(progress(0, True, 50, 0.04), 4)
        self.assertIsNone(score({"valid": False}))

    def test_outputs_are_policy_weights(self):
        prior = {"w": np.array([-0.88, -0.036])}
        M = initial([0.1, -0.1, 0.2, -0.2], prior)
        np.testing.assert_allclose(M @ [0, 1], [0.2, -0.2, -0.44, -0.36])
        np.testing.assert_allclose(M @ [1, 0], [0.1, -0.1, -0.44, -0.36])

    def test_policy_drives_excitation_without_teacher(self):
        e = Dip({})
        for a in [[1, 0], np.full(4, np.nan), [0, 0, 2, 0]]:
            with self.assertRaises(ValueError):
                e.step(a)
        e.prior = {"q0": np.zeros(2), "basis": np.eye(2)}
        e.h = SimpleNamespace(
            position=[0, 1], speed=[0, 1], span=np.ones(2), A=np.eye(2)
        )
        e.act = np.zeros(2)
        e.value = 0
        info = {
            "valid_transition": True,
            "reason": "running",
            "success": False,
            "terms": {"effort": 0, "smooth": 0},
        }
        e.body = SimpleNamespace(
            bias=np.full(2, 0.5),
            bottom=False,
            lock=0,
            goal=0.04,
            fk=SimpleNamespace(qpos=np.ones(2), qvel=np.ones(2)),
            step=Mock(return_value=(None, 1.0, False, False, info)),
        )
        e.drop = 0.0
        with (
            patch.object(Controller, "action", side_effect=AssertionError("teacher")),
            patch.object(e, "features", return_value=np.zeros(9)),
        ):
            _, r, *_ = e.step([1, -1, 0, 0])
        np.testing.assert_allclose(
            e.body.step.call_args.args[0], [0.05 / 1.01, -0.05 / 1.01], atol=1.0e-6
        )
        self.assertEqual(r, 0)
