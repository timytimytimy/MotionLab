"""Isolated checks for deep refine."""

import unittest

import numpy as np

from motionlab.body.physics import mj, model, project, tangent
from motionlab.data.feedback import features
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies.deep_refine.deep_refine import backward, geometry


class FullSequenceTest(unittest.TestCase):
    def test_affine_step_matches_stacked_least_squares(self):
        # Compare against a dense independent solve over all actions at once.
        h, k, n = 5, 2, 6
        rng = np.random.default_rng(27)
        A = rng.normal(size=(h, n, n)) * 0.4
        B = rng.normal(size=(h, k, n))
        J = rng.normal(size=(h, 3, n))
        residual = rng.normal(size=(h, 3))
        gains, shift = backward(A, B, J, residual)
        z = np.zeros(n)
        controls = []
        for i in range(h):
            action = gains[i] @ z + shift[i]
            controls.extend(action)
            z = z @ A[i] + action @ B[i]

        def objective(u):
            z = np.zeros(n)
            score = []
            for i, action in enumerate(u.reshape(h, k)):
                z = z @ A[i] + action @ B[i]
                score.extend(
                    [
                        z[:-k],
                        z[-k:] * np.sqrt(0.02),
                        J[i] @ z + residual[i],
                        action * np.sqrt(30.0),
                    ]
                )
            return np.concatenate(score)

        base = objective(np.zeros(k * h))
        derivative = np.column_stack([objective(u) - base for u in np.eye(k * h)])
        solution = np.linalg.lstsq(derivative, -base, rcond=None)[0]
        np.testing.assert_allclose(controls, solution, atol=1.0e-11)
        _, unchanged = backward(A, B, J, residual * 0.0)
        np.testing.assert_allclose(unchanged, 0)

    @unittest.skipUnless(
        (PROJECT_ROOT / "runs/deep/precise/serial.npz").exists(),
        "No local physical recording",
    )
    def test_joint_and_com_derivatives_with_free_root(self):
        m = model()
        d = mj.MjData(m)
        with np.load(PROJECT_ROOT / "runs/deep/precise/serial.npz") as r:
            d.qpos[:] = r["states"][200, : m.nq]
        project(m, d)
        p = d.qpos.copy()
        _, jac = geometry(m, d, True)
        _, jac2, stabilizer = geometry(m, d, True, balance=True)
        np.testing.assert_allclose(jac2, jac)
        np.testing.assert_allclose(stabilizer[:2, :2], 0.02 * np.eye(2))
        np.testing.assert_allclose(stabilizer[2:, :2], 0.02 * np.eye(2))
        _, idx = tangent(m)
        scale = features(m)[1][: len(idx)]
        rng = np.random.default_rng(8)
        for dx in rng.standard_normal((5, len(idx))):

            def value(e, dx=dx):
                d.qpos[:] = p
                d.qpos[idx] += scale * e * dx
                d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
                project(m, d)
                return geometry(m, d, False)

            finite = (value(1.0e-5) - value(-1.0e-5)) / 2.0e-5
            np.testing.assert_allclose(jac @ dx, finite, atol=1.0e-7)
        np.testing.assert_allclose(jac[:, 2], [0.02, 0, 0], atol=1e-10)
