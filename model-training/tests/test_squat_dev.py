"""Regression checks for the experiment, separate from approval for sport training."""

import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np


class Development(unittest.TestCase):
    def test_recruitment(self):
        from squat_analysis import recruitment

        # Independent signed moments, passive tension, including an unreachable request.
        R = np.array([[1.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        a, f, p = recruitment(R, np.array([15.0, -100.0]), lambda u: 2 + 20 * u)
        np.testing.assert_allclose(f, 2 + 20 * a)
        np.testing.assert_allclose(p, 2)
        self.assertTrue(np.all((a >= 0) & (a <= 1)))
        self.assertLess(abs((R @ f)[0] - 15), 0.1)
        self.assertAlmostEqual((R @ f)[1], -22, places=4)

    @unittest.skipUnless(os.getenv("TSM_DIR"), "native assets")
    def test_mass_matrix(self):
        import mujoco as mj
        from d0_chart import Source
        from squat_body import FRAMES, physical_frames

        rig = Source(Path(os.environ["TSM_DIR"]))
        m, d = rig.m, rig.d
        mj.mj_forward(m, d)
        original = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, original, d.qM)
        expected = original.copy()
        for name in FRAMES:
            j = m.body(name).id
            p, w = np.zeros((2, 3, m.nv))
            mj.mj_jacBodyCom(m, d, p, w, j)
            expected -= p.T @ p * m.body_mass[j] + w.T @ w
        pose = d.qpos.copy()
        unchanged = [
            v.copy() for v in (m.eq_data, m.dof_armature, m.geom_friction, m.jnt_range)
        ]
        physical_frames(m)
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        mj.mj_fullM(m, original, d.qM)
        np.testing.assert_allclose(original, expected, atol=1e-11)
        np.linalg.cholesky(original)
        for a, b in zip(
            unchanged, (m.eq_data, m.dof_armature, m.geom_friction, m.jnt_range)
        ):
            np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(find_spec("gymnasium") and os.getenv("DN_PROBE"), "native Gym")
    def test_restore_and_limit(self):
        from squat_env import SquatEnv

        e = SquatEnv(horizon=3, task="shallow")
        try:
            first, _ = e.reset(seed=4)
            self.assertTrue(e.observation_space.contains(first))
            with self.assertRaises(ValueError):
                e.step(np.ones(437))
            a = np.zeros(438, np.float32)
            e.step(a)
            save = json.loads(json.dumps(e.checkpoint()))
            next_obs = e.step(a)[0]
            end = e.step(a)
            self.assertEqual(end[2:4], (False, True))
            self.assertFalse(end[4]["success"])
            with self.assertRaises(RuntimeError):
                e.step(a)
            np.testing.assert_array_equal(e.reset()[0], first)
            e.reset(options={"checkpoint": save})
            np.testing.assert_array_equal(e.step(a)[0], next_obs)
            self.assertEqual(e.step(a)[1:], end[1:])
        finally:
            e.close()
