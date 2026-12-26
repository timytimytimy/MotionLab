import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from dip_evaluate import Push
from dip_policy import Dip, balance_reward, drift_risk, initial, progress, score
from stand_regulate import Controller


class TestDipPolicy(unittest.TestCase):
    def test_balance_credit(self):
        ideal = {"balance": 0.25, "feet": 0.2, "torso": 0.15}
        self.assertAlmostEqual(balance_reward("B", ideal, True, 0, 0), 0.02)
        self.assertEqual(balance_reward("B", ideal, False, 0, 0), 0)
        for key in ideal:
            worse = {**ideal, key: 0}
            self.assertLess(balance_reward("B", worse, True, 0, 0), 0.02)
        with self.assertRaises(ValueError):
            Dip({}, reward_mode="Z")

    def test_recovery_requires_reducing_drift(self):
        ideal = {"balance": 0.25, "feet": 0.2, "torso": 0.15}
        inward = drift_risk(0.04, -0.1)
        outward = drift_risk(0.04, 0.1)
        self.assertLess(inward, outward)
        self.assertEqual(inward, drift_risk(-0.04, 0.1))
        gain = balance_reward("C", ideal, False, inward, outward)
        loss = balance_reward("C", ideal, False, outward, inward)
        self.assertGreater(gain, 0)
        self.assertLess(gain + loss, 0)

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
            session=SimpleNamespace(
                live=SimpleNamespace(knee=SimpleNamespace(rescues=[]))
            ),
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

    def test_declared_torso_impulse(self):
        m = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="torso"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
        )
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        for ms in (0.5, 0.25):
            m.opt.timestep = ms / 1000
            for sign in (1, -1):
                fixture = Push(20 * sign)
                for k in range(int(300 / ms)):
                    d.qfrc_applied[:] = 0
                    fixture.apply(m, d, k)
                    expected = 20 * sign if 200 <= k * ms < 250 else 0
                    self.assertEqual(d.qfrc_applied[0], expected)
                    self.assertFalse(np.any(d.qfrc_applied[1:]))
                self.assertAlmostEqual(fixture.impulse, sign)
        with self.assertRaises(ValueError):
            Push(50)

    def test_separate_depth_courses(self):
        for task, goal in (("dip", 0.04), ("bridge", 0.08), ("shallow", 0.12)):
            env = Dip(
                {
                    "basis": np.zeros((8, 84)),
                    "task": np.array(task),
                    "horizon": np.array(200),
                }
            )
            self.assertEqual(env.body.task, task)
            self.assertEqual(env.action_space.shape, (10,))
            self.assertEqual(env.observation_space.shape, (15,))
            self.assertEqual(progress(goal / 2, False, 0, goal), 0.5)
            self.assertEqual(env.body.horizon, 200)
        with self.assertRaises(ValueError):
            Dip({}, task="stand")

    def test_alternating_contact_fixed_point(self):
        from trc_reduced import solve_geometry

        # J -> 2-J oscillates forever under ordinary fixed-point iteration.
        # The coupled solve must find J=1 and pass the original check.
        surface = SimpleNamespace(
            J=np.zeros((1, 1)), axes=[[0]], linearize=lambda *args: None
        )

        def refine(m, d, P, a):
            if abs(a[0] - 1) < 1e-12:
                return False
            surface.J[0, 0] = 2 - a[0]
            return True

        def residual(a):
            return a - surface.J[0]

        sol, _ = solve_geometry(
            surface, None, None, None, np.zeros(1), refine, residual, lambda s: s
        )
        np.testing.assert_allclose(sol.x, [1.0], atol=1e-12, rtol=0)
        with self.assertRaisesRegex(ValueError, "geometry"):
            solve_geometry(
                surface,
                None,
                None,
                None,
                np.zeros(1),
                lambda *args: True,
                residual,
                lambda s: s,
            )
