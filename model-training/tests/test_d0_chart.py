import os
import unittest
from pathlib import Path

import numpy as np
from d0_chart import Source, mj
from d0_pelvis import evaluate
from d0_rigid import align
from scipy.spatial.transform import Rotation


@unittest.skipUnless(os.getenv("TSM_DIR"), "donors")
class D0Chart(unittest.TestCase):
    def test_segment_jac(self):
        self.check_basis(True)

    def test_rigid(self):
        rng = np.random.default_rng(12)
        q = rng.normal(size=(6, 3))
        q -= q.mean(0)
        rot = Rotation.from_rotvec([0.2, -0.5, 0.4]).as_matrix()
        R, e = align(np.stack([q] * 50 + [q @ rot.T]))
        np.testing.assert_allclose(R[-1], rot, atol=1e-12)
        self.assertLess(e.max(), 1e-12)
        with self.assertRaises(ValueError):
            align(np.ones((51, 6, 3)))

    def test_fk_and_basis(self):
        self.check_basis(False)

    def check_basis(self, segment):
        r = Source(Path(os.environ["TSM_DIR"]))
        r.segment_only = segment
        r.feet = [r.m.body("calcn_" + s).id for s in "lr"]
        r.goal_pos = r.d.xpos[r.feet].copy()
        r.goal_R = r.d.xmat[r.feet].reshape(2, 3, 3).copy()
        a = np.random.default_rng(57).normal(size=(9, 3)) * 0.1
        r.torso_cluster = (a[:4], a[:4])
        x = r.x0.copy()
        target = r.fk(x)
        x[3:6] = [0.1, -0.15, 0.2]
        x[6:] = 0.25 * r.bounds[0, 6:] + 0.75 * r.bounds[1, 6:]
        _, J, _, A = evaluate(r, x, target, a, a)
        d = mj.MjData(r.m)
        d.qpos[:7] = r.d.qpos[:7]
        r.ex.forward(
            d, {n: z * r.factors.get(n, 1) for n, z in zip(r.names, x[6:], strict=True)}
        )
        np.testing.assert_allclose(d.qpos, r.d.qpos, atol=1e-12, rtol=0)

        def f(q):
            e, _, c, _ = evaluate(r, q, target, a, a)
            return np.r_[e, c]

        numeric = np.column_stack(
            [(f(x + dx) - f(x - dx)) / 2e-6 for dx in 1e-6 * np.eye(len(x))]
        )
        np.testing.assert_allclose(np.vstack((J, A)), numeric, atol=1e-8, rtol=1e-7)
