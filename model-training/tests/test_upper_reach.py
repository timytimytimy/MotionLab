import os
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from upper_contact import build
from upper_reach import JOINTS, endpoints
from upper_replay import gap


class UpperReach(unittest.TestCase):
    def test_gap(self):
        v = np.array([[-0.1, -0.03, 0], [-0.1, 0.03, 0], [0.1, 0, 0]])
        self.assertAlmostEqual(gap(v), -0.0145)
        self.assertAlmostEqual(gap(v + [0.1145, 0, 0]), 0.0)
        self.assertAlmostEqual(gap(v + [0.115, 0, 0]), 0.0005)
        with self.assertRaises(ValueError):
            gap(v + [0, 0, 2])

    @unittest.skipUnless(os.getenv("TSM_DIR"), "donors")
    def test_hand_jacobian(self):
        ex = build(Path(os.environ["TSM_DIR"]))
        d = mj.MjData(ex.m)
        for s in "rl":
            names = [j + "_" + s for j in JOINTS]
            pose = dict(
                zip(names, np.deg2rad([10, 73, 20, 60, 30, 7, -20]), strict=True)
            )
            B = ex.forward(d, pose)
            points = endpoints(d, s)
            for p, point in enumerate(points):
                J = np.zeros((3, ex.m.nv))
                mj.mj_jac(ex.m, d, J, None, point, ex.m.body("capitate_" + s).id)
                for n in names:

                    def f(h, n=n, s=s, p=p, pose=pose):
                        ex.forward(d, pose | {n: pose[n] + h})
                        return endpoints(d, s)[p]

                    np.testing.assert_allclose(
                        (f(1e-6) - f(-1e-6)) / 2e-6,
                        J @ B[:, ex.names.index(n)],
                        rtol=0,
                        atol=1e-7,
                    )
                ex.forward(d, pose)
