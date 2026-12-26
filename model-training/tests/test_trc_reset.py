import os
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from trc_defaults import audit
from trc_static import allocate
from trc_thumb import Thumb, parameters


class Reset(unittest.TestCase):
    def test_bounded(self):
        G = np.array([[1.0], [0.0]])
        M = np.array([[0.0, 0.0], [2.0, 2.0]])
        f, x = allocate(G, M, np.array([1.0, 2.0]))
        np.testing.assert_allclose(f, [1])
        np.testing.assert_allclose(x, [0.5, 0.5])
        for rhs in [[1.0, 5.0], [-1.0, 0.0]]:
            with self.assertRaises(ValueError):
                allocate(G, M, np.array(rhs))

    def test_donor_order(self):
        folder = Path(os.environ["TSM_DIR"])
        rows = list(audit(folder))
        a, b, c, d = [{k: v for k, v in x.items() if k != "order"} for x in rows]
        self.assertEqual(a, c)
        self.assertEqual(b, d)
        self.assertNotEqual(a, b)

    def test_thumb_native(self):
        ref = parameters(Path(os.environ["TSM_DIR"]))
        thumb = Thumb.__new__(Thumb)
        thumb.ref = ref
        for v in [-0.05, 0, 0.05]:
            d = mj.MjData(ref)
            d.qpos[0] = 0.07
            d.qvel[0] = v
            d.act[:] = [0.1, 0.2, 0.3, 0.4]
            mj.mj_forward(ref, d)
            actual = thumb.forces(
                np.tile(d.actuator_length, 2),
                np.tile(d.actuator_velocity, 2),
                np.tile(d.act, 2),
            )
            np.testing.assert_allclose(
                actual, -np.tile(d.actuator_force, 2), atol=1e-10
            )
